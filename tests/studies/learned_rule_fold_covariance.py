r"""Registered evidence for the covariance between folds of a learned-rule value.

The subject is the reported interval of ``ey_learned_rule`` and ``ate_learned_rule``, whose
variance is the influence curve's plus :math:`\max(0, C)`, with :math:`C` the estimated covariance
between folds (:mod:`cleverly.inference.fold_covariance`). ``learned-rule-cvtmle-boundary``
measured the interval without that part: at a law with no treatment effect it covered about 0.89
of the time. This study asks four things:

1. Where the rules have not settled (no, a weak or a constant effect), does the interval of the
   value and of its contrast with a known regime cover at least 0.92 (``unsettled_coverage``,
   ``contrast_calls``)?
2. Where they have settled, does the interval stay calibrated (``settled_calibration``)?
3. Does the same hold for each rule learner and each composition whose interval carries the term
   (``rule_learner_coverage``, ``composition_coverage``)?
4. Can the study see the term at all (``term_necessity``)? The curve alone must under-cover, and
   the sum of squares :math:`\sum (\omega_v T_{vu})^2` in place of :math:`C` must give a standard
   error that is too large.

Two more families report and gate nothing. ``composition_contrasts`` reads the contrasts of the
compositions. ``coverage_limits`` reads learners whose fold rules jump between rules, an effect
that is 0 for most rows, 30 clusters and boosted trees.

Truth: the value of the fit's own fold rules, by quadrature on the exact law
(:mod:`tests.studies._learned_rule_fold_covariance_law`). Every fit uses the known mechanism
except ``estimated_mechanism``. No comparator computes this variance.

No cell sets a support label. Every fit of the learned rule's own value is experimental whatever
this study reads (:data:`cleverly._support.LEARNED_RULE_REASON`).

The 2026-12-28 results use the earlier intervals. On a future run, separation counts
as a miss for a floor and leaves the denominator for a ceiling or a test of undercoverage.
Keep every point and diagnostic standard error. Test losses separately at every split.
The pilot's joint probability of passing no longer assures 0.90. Holding shown hits fixed, the projected lower
ends are below 0.92 for fold_targeting (0.8794) and strata at W2 = 0 (0.9166) and W2 = 1
(0.9197). These scenarios do not change the recorded verdicts.

Red cells, read as declared before the run. A coverage leg is red when its interval does not meet
the gate, so a cell whose estimate is above 0.92 and whose lower end is below it is red.

- The primary, or a coverage leg of ``unsettled_coverage`` at 2,000 rows: the term does not ship.
- A coverage leg of ``contrast_calls``: the term ships for the reported estimates, and the docs
  give the number for ``result.contrast()`` on a learned value.
- A coverage leg of ``no_effect_500_rows``: the term ships, and the docs say that it fails at
  500 rows.
- A coverage leg of ``rule_learner_coverage`` or ``composition_coverage``, or a row of
  ``composition_contrasts`` whose interval lies wholly below 0.92: the term ships, and
  the docs name that learner or composition with its number until the cell is diagnosed.
- ``settled_calibration``, any SE ratio wholly outside its band, or the primary's bias leg: the
  term waits for a diagnosis. An SE-ratio interval that only straddles an edge of the band is
  inconclusive, and the term waits too. No draws are added to a finished run.
- ``term_necessity``: the study cannot see the term, so it is void.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learned_rule_fold_covariance_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SEED = 20332081
RESAMPLING_SEED = 20332082

#: The primary: the value of ``no_effect`` on its own seeds. Its gate reads coverage against 0.90,
#: the bias against 0.25 error SDs, and the SE ratio against the framework's sanity band.
PRIMARY_REPLICATES = 2_000
PRIMARY_CELL = "no_effect"
PRIMARY_SCENARIO = "exceptional"
PRIMARY_N = law.CELLS[PRIMARY_CELL].n
SCENARIOS = {PRIMARY_SCENARIO: (law.VALUE,)}

#: Why a declared run is refused, or empty once the study is declared.
DECLARATION_PENDING = ""

#: The draws of each fitted setting, sized from ``learned_rule_fold_covariance_pilot.csv`` so that
#: every gated property cell passes together with a chance of at least 0.90
#: (``tests/unit/test_learned_rule_fold_covariance_design.py``). A setting whose coverage or SE ratio
#: sits closest to its edge takes the most.
CELL_REPLICATES = {
    "settled": 8_000,
    "settled_20_covariates": 16_000,
    "no_effect": 30_000,
    "weak_effect": 20_000,
    "constant_effect": 100_000,
    "no_effect_5_folds": 8_000,
    "no_effect_500_rows": 30_000,
    "blip_learner": 12_000,
    "classification_learner": 12_000,
    "ep_learner": 16_000,
    "weights": 40_000,
    "strata": 12_000,
    "levels": 8_000,
    "clusters_200": 8_000,
    "fold_targeting": 40_000,
    "stacked": 8_000,
    "estimated_mechanism": 8_000,
    "five_splits": 8_000,
    "clusters_30": 8_000,
    "bic_10_folds": 2_000,
    "bic_5_folds": 2_000,
    "boosting": 2_000,
    "main_terms_05_10_folds": 8_000,
    "main_terms_10_10_folds": 8_000,
    "main_terms_05_5_folds": 8_000,
    "main_terms_10_5_folds": 8_000,
    "no_effect_for_most": 2_000,
}

SETTLED = "settled_calibration"
UNSETTLED = "unsettled_coverage"
CALLS = "contrast_calls"
RULE_LEARNERS = "rule_learner_coverage"
COMPOSITIONS = "composition_coverage"
COMPOSITION_CONTRASTS = "composition_contrasts"
LIMITS = "coverage_limits"
NECESSITY = "term_necessity"

#: The family of each fitted setting's value readings.
FAMILY_OF = (
    dict.fromkeys(("settled", "settled_20_covariates"), SETTLED)
    | dict.fromkeys(
        ("no_effect", "weak_effect", "constant_effect", "no_effect_5_folds", "no_effect_500_rows"),
        UNSETTLED,
    )
    | dict.fromkeys(("blip_learner", "classification_learner", "ep_learner"), RULE_LEARNERS)
    | dict.fromkeys(
        (
            "weights",
            "strata",
            "levels",
            "clusters_200",
            "fold_targeting",
            "stacked",
            "estimated_mechanism",
            "five_splits",
        ),
        COMPOSITIONS,
    )
    | dict.fromkeys(
        (
            "clusters_30",
            "bic_10_folds",
            "bic_5_folds",
            "boosting",
            "main_terms_05_10_folds",
            "main_terms_10_10_folds",
            "main_terms_05_5_folds",
            "main_terms_10_5_folds",
            "no_effect_for_most",
        ),
        LIMITS,
    )
)

#: The families that gate nothing.
REPORTED = (COMPOSITION_CONTRASTS, LIMITS)

#: The settings whose ``result.contrast()`` is read.
CALLED = ("no_effect", "weak_effect", "constant_effect", "no_effect_5_folds")

#: The two controls, both on the draws of ``no_effect``.
CURVE_ALONE = "curve_alone"
SQUARED_TRANSFERS = "squared_transfers"
NECESSITY_CELLS = (
    *(f"no_effect__{tag}__{CURVE_ALONE}" for tag in ("value", "none", "all")),
    f"no_effect__value__{SQUARED_TRANSFERS}",
)

#: The settings whose value and contrasts both read the SE ratio. Every other gated setting reads
#: it for the value alone, and ``contrast_calls`` reads coverage alone.
RATIO_OF_CONTRASTS = (
    "settled",
    "no_effect",
    "weak_effect",
    "constant_effect",
    "no_effect_5_folds",
)


def family_of(setting: str, tag: str) -> str:
    """The property family that reads ``tag`` of ``setting``."""
    family = FAMILY_OF[setting]
    if family == COMPOSITIONS and not tag.startswith("value"):
        return COMPOSITION_CONTRASTS
    return family


def reads_se_ratio(family: str, cell: str) -> bool:
    """Whether a gated cell's verdict reads its SE ratio."""
    if family in (*REPORTED, CALLS):
        return False
    if family == NECESSITY:
        return cell.endswith(SQUARED_TRANSFERS)
    setting, tag = cell.split("__")
    return tag.startswith("value") or setting in RATIO_OF_CONTRASTS


def _property_cells() -> dict[str, tuple[str, ...]]:
    out: dict[str, list[str]] = {
        family: []
        for family in (
            SETTLED,
            UNSETTLED,
            CALLS,
            RULE_LEARNERS,
            COMPOSITIONS,
            COMPOSITION_CONTRASTS,
            LIMITS,
        )
    }
    for setting, cell in law.CELLS.items():
        for tag in law.reading_tags(cell):
            out[family_of(setting, tag)].append(f"{setting}__{tag}")
    out[CALLS] = [f"{setting}__{tag}" for setting in CALLED for tag in law.KNOWN]
    return {family: tuple(cells) for family, cells in out.items()} | {NECESSITY: NECESSITY_CELLS}


PROPERTY_CELLS = _property_cells()

#: What a row carries beside the shared schema. ``curve_std_error`` is the standard error without
#: the term. ``copied`` is 1 when the reported standard error is 0, because the rule gave every row
#: the comparator's arm. ``rule_rows_checked`` counts the validation rows whose refit rule is the
#: fit's, and ``solver_warnings`` the solver warnings of the fit and its refits.
HARNESS_COLUMNS = ("withheld", "curve_std_error", "copied", "rule_rows_checked", "solver_warnings")

HARNESS_ARTIFACT = "harness.csv.gz"

STUDY = StudyRecord(
    name="Covariance between folds of a learned rule",
    slug="learned-rule-fold-covariance",
    artifacts=ROOT / "tests" / "canonical" / "learned_rule_fold_covariance",
    document="docs/technical-reference/method-evidence/learned-rule-fold-covariance.md",
    anchor="covariance-between-folds-of-a-learned-rule",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-learned-rule-fold-covariance",
    reference=None,
    failure_bound={"cleverly-learned-rule-fold-covariance": 0.01},
    modules=(
        "tests/studies/learned_rule_fold_covariance.py",
        "tests/studies/learned_rule_fold_covariance_properties.py",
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
    runner_module="tests.studies.learned_rule_fold_covariance",
    properties_module="tests.studies.learned_rule_fold_covariance_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="gated",
    extra_artifacts=(HARNESS_ARTIFACT,),
    truth_varies_by_replicate=True,
)

CONFIGURATION = {
    "interval_delivery": (
        "Count separation as a miss for floors. Read ceilings and undercoverage only among "
        "shown intervals. An upper test needs at least one shown interval. Retain every fit "
        "for bias and SE calibration. Restore each loss to both denominators at every split."
    ),
    "fit": (
        "TMLE(learned_rule=<rule>, interventions=[Static(1), Static(0)] where the setting reads "
        "contrasts, n_folds=<folds>, cv_evaluation=True, targeting_scheme='pooled', "
        "g_bounds='auto', random_state=<fold seed>), every other setting the constructor's "
        "default; treatment_probabilities=<the law's> except in estimated_mechanism"
    ),
    "settings": {name: repr(cell) for name, cell in law.CELLS.items()},
    "cell_replicates": dict(CELL_REPLICATES),
    "truth": (
        "per replication: refit each fold's rule through the package, require the stored fold "
        "rule on every row, integrate its value by the trapezoid rule on 4001 points of W1 for "
        "each W2, and average with the record's fold weights; a contrast subtracts the known "
        "regime's value"
    ),
    "coverage": (
        "a copied contrast has the interval [0, 0], read to 1e-9; its row records the standard "
        "error 1e-12"
    ),
    "term_necessity": (
        "no_effect's draws: the curve's standard error alone, whose coverage interval must lie "
        "below 0.92; and the curve's variance plus the sum of the squared transfers, whose "
        "SE-ratio interval must lie above 1.07"
    ),
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed; the truth depends on the fit, so none here."""
    if scenario not in SCENARIOS or n != PRIMARY_N:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r} at n = {n}")
    return law.draw(law.CELLS[PRIMARY_CELL], seed), {}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def harness_columns(fitted: law.Measured, item: law.Reading) -> dict[str, Any]:
    """The harness columns of one row of a draw's fit."""
    return {
        "curve_std_error": item.curve_std_error,
        "copied": int(item.copied),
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
    law.require_delivery(rows, (*HARNESS_COLUMNS, "ci_lower", "ci_upper"))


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
