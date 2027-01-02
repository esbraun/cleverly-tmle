r"""Registered evidence for the regret allowance of the optimal rule's value.

The subject is the reported interval of ``ey_optimal_rule`` and ``ate_optimal_rule``. The estimate
is centred on the value of the rules that the folds learned, below the optimal value by their
regret. The interval moves the end that the regret puts at risk by an estimate of it
(:mod:`cleverly.inference.regret`). This study asks four things:

1. Does the interval stay calibrated for the optimal value, with coverage between 0.92 and 0.98, as
   covariates are added, with 5 folds and with 500 rows (``regret_coverage``)?
2. Does it cover at least 0.92 at 10,000 rows with 40 covariates (``regret_large_sample``)?
3. Can the study see the allowance (``allowance_necessity``)? On the draws of ``covariates_20``, the
   interval without the allowance and the one with it on the other end must both cover less than
   0.92.
4. How far does the interval fall short where theory gives no interval, or where the folds agree
   on a wrong rule? ``regret_compositions`` and ``regret_limits`` report and gate nothing.

Truth: the value of the rule that treats where the law's effect is positive, by quadrature on the
exact law (:mod:`tests.studies._learned_rule_optimal_regret_law`). Every fit uses the known
mechanism. No comparator computes this interval.

The primary is the setting with 2 covariates. With more of them the estimate is biased by design,
because the regret is not removed from it, so the framework's bias leg would test another claim.
``regret_coverage`` gates those settings on their coverage alone. The primary covers about 0.95 with
or without the allowance, so it is evidence for the interval at a small regret and never for the
allowance.

No cell sets a support label. Every fit of the optimal rule's value is experimental whatever this
study reads (:data:`cleverly._support.OPTIMAL_RULE_REASON`).

The 2026-12-28 results use the earlier intervals. On a future run, separation counts
as a miss for a floor and leaves the denominator for a ceiling or a test of undercoverage.
Keep every point and diagnostic standard error. Test losses separately at every split.
The pilot's joint probability of passing no longer assures 0.90. The earlier screen
found 4 of 328 draws withheld in small_constant_effect, a diagnostic setting.

Red cells, read as declared before the run. A coverage cell is red when its 99% interval does not
meet the gate, so a cell whose estimate is above 0.92 and whose lower end is below it is red. When
several readings apply, the first of this list holds, and 4 and 5 can both hold:

1. ``allowance_necessity``: the study cannot see the allowance, so it is void.
2. The coverage leg of the primary, or ``covariates_2`` or ``covariates_20`` red at the floor: the
   allowance does not ship, and the interval states that it leaves the regret out.
3. The allowance waits for a diagnosis: ``regret_large_sample``, because the allowance is then too
   small at 10,000 rows; the primary's bias or SE-ratio leg; and any cell or the primary with more
   failed fits than its bound of 1%.
4. ``covariates_30``, ``covariates_20_5_folds`` or ``covariates_10_500_rows`` red at the floor: the
   allowance ships, and the reference page says that it fails with 30 covariates at 2,000 rows, with
   5 folds or at 500 rows.
5. A cell of ``regret_coverage`` that is red only because its interval passes 0.98: the allowance
   ships, and the page states the over-coverage.

A cell that ships red is diagnosed first. When the diagnosis finds no defect, the study is registered
under ``publication_policy="reporting"`` with an owner row; a defect is fixed instead.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learned_rule_optimal_regret_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SEED = 20331281
RESAMPLING_SEED = 20331282

#: The primary: the value of ``covariates_2`` on its own seeds. Its gate reads coverage against
#: 0.90, the bias against 0.25 error SDs, and the SE ratio against the framework's sanity band.
PRIMARY_REPLICATES = 2_000
PRIMARY_CELL = "covariates_2"
PRIMARY_SCENARIO = "non_exceptional"
PRIMARY_N = law.CELLS[PRIMARY_CELL].sample.n
SCENARIOS = {PRIMARY_SCENARIO: (law.VALUE,)}

#: Why a declared run is refused, or empty once the study is declared.
DECLARATION_PENDING = ""

COVERAGE = "regret_coverage"
LARGE_SAMPLE = "regret_large_sample"
NECESSITY = "allowance_necessity"
COMPOSITIONS = "regret_compositions"
LIMITS = "regret_limits"

#: The family of each fitted setting's readings.
FAMILY_OF = (
    dict.fromkeys(
        (
            "covariates_2",
            "covariates_20",
            "covariates_30",
            "covariates_20_5_folds",
            "covariates_10_500_rows",
        ),
        COVERAGE,
    )
    | {"covariates_40_10000_rows": LARGE_SAMPLE}
    | dict.fromkeys(
        ("weights", "strata", "contrasts", "contrasts_reversed", "levels", "ep_learner"),
        COMPOSITIONS,
    )
    | dict.fromkeys(
        (
            "weak_effect",
            "small_constant_effect",
            "very_weak_effect",
            "very_small_constant_effect",
            "bic_learner",
            "ridge_learner",
            "no_effect",
        ),
        LIMITS,
    )
)

#: The families that gate nothing.
REPORTED = (COMPOSITIONS, LIMITS)

#: The draws of each fitted setting. The gated ones are sized from
#: ``learned_rule_optimal_regret_pilot.csv`` so that every gated cell passes together with a chance
#: of at least 0.90 (``tests/unit/test_learned_rule_optimal_regret_design.py``).
CELL_REPLICATES = {
    setting: 4_000 if family in REPORTED else 8_000 for setting, family in FAMILY_OF.items()
} | {"ridge_learner": 2_000, "no_effect": 2_000}

#: The setting whose draws the two controls read.
CONTROL_SETTING = "covariates_20"
NO_ALLOWANCE = "no_allowance"
WRONG_SIDE = "wrong_side"
NECESSITY_CELLS = tuple(f"{CONTROL_SETTING}__value__{kind}" for kind in (NO_ALLOWANCE, WRONG_SIDE))

PROPERTY_CELLS = {
    family: tuple(
        f"{setting}__{tag}"
        for setting, cell in law.CELLS.items()
        if FAMILY_OF[setting] == family
        for tag in law.reading_tags(cell)
    )
    for family in (COVERAGE, LARGE_SAMPLE, COMPOSITIONS, LIMITS)
} | {NECESSITY: NECESSITY_CELLS}

#: What a row carries beside the shared schema. ``learned_truth`` is the target for the fit's own
#: fold rules, so the true regret of the fit is its distance from ``truth``. ``allowance`` and
#: ``unsettled`` are the package's estimates. ``covered_without`` and ``learned_covered`` read the
#: interval without the allowance, against ``truth`` and against ``learned_truth``.
#: ``curve_std_error`` is the standard error without the covariance between folds.
#: ``rule_rows_checked`` counts the validation rows whose refit rule is the fit's.
HARNESS_COLUMNS = (
    "withheld",
    "learned_truth",
    "allowance",
    "unsettled",
    "covered_without",
    "learned_covered",
    "curve_std_error",
    "rule_rows_checked",
    "solver_warnings",
)

HARNESS_ARTIFACT = "harness.csv.gz"

STUDY = StudyRecord(
    name="Regret allowance of the optimal rule",
    slug="learned-rule-optimal-regret",
    artifacts=ROOT / "tests" / "canonical" / "learned_rule_optimal_regret",
    document="docs/technical-reference/method-evidence/learned-rule-optimal-regret.md",
    anchor="regret-allowance-of-the-optimal-rule",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-learned-rule-optimal-regret",
    reference=None,
    failure_bound={"cleverly-learned-rule-optimal-regret": 0.01},
    modules=(
        "tests/studies/learned_rule_optimal_regret.py",
        "tests/studies/learned_rule_optimal_regret_properties.py",
        "tests/studies/_learned_rule_optimal_regret_law.py",
        "tests/studies/_learned_rule_fold_covariance_law.py",
        "tests/studies/_learned_rule_law.py",
        "tests/studies/_learned_rule_compositions_law.py",
        "tests/studies/_learned_rule_ep_law.py",
        "tests/studies/_learned_rule_intermediate_law.py",
        "tests/studies/_learned_rule_learners_law.py",
        "tests/studies/_learned_rule_optimal_law.py",
        "tests/studies/_learned_rule_split_mean_law.py",
        "src/cleverly/estimators/tmle.py",
        "src/cleverly/estimators/_nuisance.py",
        "src/cleverly/inference/fold_covariance.py",
        "src/cleverly/inference/influence.py",
        "src/cleverly/inference/regret.py",
        "src/cleverly/inference/results.py",
        "src/cleverly/interventions/learned.py",
        "src/cleverly/interventions/_rule_learners.py",
        "src/cleverly/targets/builtin.py",
        "src/cleverly/learners/crossfit.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.learned_rule_optimal_regret",
    properties_module="tests.studies.learned_rule_optimal_regret_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="gated",
    extra_artifacts=(HARNESS_ARTIFACT,),
)

CONFIGURATION = {
    "interval_delivery": (
        "Count separation as a miss for floors. Read ceilings and undercoverage only among "
        "shown intervals. An upper test needs at least one shown interval. Retain every fit "
        "for bias and SE calibration. Restore each loss to both denominators at every split."
    ),
    "fit": (
        "TMLE(learned_rule=<rule>, estimands=['ey_optimal_rule'] plus 'ate_optimal_rule' against "
        "Static(1) and Static(0) where the setting reads contrasts, n_folds=<folds>, "
        "cv_evaluation=True, targeting_scheme='pooled', g_bounds='auto', "
        "random_state=<fold seed>), every other setting the constructor's default; "
        "treatment_probabilities=<the law's>"
    ),
    "settings": {name: repr(cell) for name, cell in law.CELLS.items()},
    "cell_replicates": dict(CELL_REPLICATES),
    "truth": (
        "the value of the rule that treats where the law's effect is positive, by the trapezoid "
        "rule on 4001 points of W1 for each W2; a contrast subtracts the known regime's value"
    ),
    "learned_truth": (
        "per replication: refit each fold's rule through the package, require the stored fold "
        "rule on every row, integrate its value and average over the folds"
    ),
    "allowance_necessity": (
        "covariates_20's draws: the reported interval with the allowance removed, and with it on "
        "the other end; each coverage interval must lie below 0.92"
    ),
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, and its truth."""
    if scenario not in SCENARIOS or n != PRIMARY_N:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r} at n = {n}")
    cell = law.CELLS[PRIMARY_CELL]
    return law.draw(cell, seed), {law.VALUE: law.optimal_values(cell)[""]}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def harness_columns(fitted: law.Measured, item: law.Reading) -> dict[str, Any]:
    """The harness columns of one row of a draw's fit."""
    return {
        "learned_truth": item.learned_truth,
        "allowance": item.allowance,
        "unsettled": item.unsettled,
        "covered_without": int(item.covered_without),
        "learned_covered": int(item.learned_covered),
        "curve_std_error": item.curve_std_error,
        "rule_rows_checked": fitted.rows_checked,
        "solver_warnings": fitted.solver_warnings,
        "withheld": int(item.withheld),
    }


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    fold_seed = stream_seed(record, "fold_partition", "primary", scenario, replicate)
    fitted = law.measured(law.CELLS[PRIMARY_CELL], frame, fold_seed)
    item = fitted.readings["value"]
    rows = [
        {
            "implementation": record.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": n,
            "estimand": law.VALUE,
            "truth": item.truth,
            "estimate": item.estimate,
            "inference_estimate": item.estimate,
            "std_error": item.std_error,
            "ci_lower": item.low,
            "ci_upper": item.high,
            "inference_scale": "identity",
            "covered": int(not item.withheld and item.low <= item.truth <= item.high),
            "initial_estimate": fitted.untargeted,
            **harness_columns(fitted, item),
        }
    ]
    _validate_primary(rows)
    return rows


def _validate_primary(rows: list[dict[str, Any]]) -> None:
    law.shared.require_delivery(rows, (*HARNESS_COLUMNS, "ci_lower", "ci_upper"))


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    scenario, replicate, _ = key
    return law.draw(law.CELLS[PRIMARY_CELL], replicate_seed(record, scenario, replicate))


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    """Draw and fit every primary replication of ``record``, with its harness columns."""
    outcomes = replication.fit_primary(
        [
            (scenario, replicate, n)
            for scenario in record.scenarios
            for replicate in range(replicates)
        ],
        partial(_primary, record),
        draw=partial(_sample, record),
        rows_at=None,
        n_jobs=n_jobs,
        implementation=record.implementation,
        seed_of=lambda key: replicate_seed(record, key[0], key[1]),
    )
    for batch in outcomes.kept:
        _validate_primary(batch)
    rows = pd.DataFrame([row for fitted in outcomes.kept for row in fitted])
    return replication.result(outcomes, rows.loc[:, [*REPLICATE_COLUMNS, *HARNESS_COLUMNS]])


def extra_artifacts(rows: pd.DataFrame) -> dict[str, Any]:
    """The harness columns of every primary replication."""
    columns = ["scenario", "replicate", "estimand", "truth", *HARNESS_COLUMNS]
    return {
        HARNESS_ARTIFACT: rows.loc[:, columns].sort_values(
            ["scenario", "replicate", "estimand"], ignore_index=True
        )
    }
