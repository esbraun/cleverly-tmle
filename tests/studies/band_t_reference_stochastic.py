"""The ``t`` band over stochastic plans, ``band-t-reference-stochastic`` (X342).

``G08.in_sample`` licenses the Student t band for a fit of known stochastic plans, and no cell of
``band-t-reference`` fits one.  This study measures that band.  One in-sample fit holds the five
static plans of ``canonical-categorical-ltmle`` and the known stochastic plans ``mix`` and
``taper`` of ``stochastic-categorical-ltmle``, on the law that both studies share: seven regimen
means and six contrasts at n = 2,000, under the learners of the static study: a quasibinomial GLM
at each node and the law's own mechanism.

**What gates.**  The ``t`` band's joint coverage, whose exact 99% interval must lie inside 0.92 to
0.98, and the pointwise control, whose joint coverage must lie below 0.95.  The rows come from the
engine of ``band-t-reference`` (:mod:`tests.studies.band_t_reference_properties`), with its
deterministic checks.

**What is reported.**  The default band's coverage on the same fits, the paired gain of ``t`` over
it, and the diagnostic df rules.  The gate reads the ``t`` band's own coverage.  It does not
separate the two references, because the default band can pass the same gate.  The paired gain
shows what the ``t`` reference adds, and it gates nothing.

**Primary.**  The same fit.  The band's reference moves no estimate, standard
error or pointwise interval, so the primary rows are the pointwise results of all 13 estimates.

The study has no comparator.  The pilot runs on its own stream and never enters a verdict.  The
reading of a red cell is declared in ``tests/canonical/band_t_reference_stochastic/regenerate.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import band_t_reference as main_study
from tests.studies import band_t_reference_properties as engine
from tests.studies.band_t_reference import STOCHASTIC_CELL, Declaration, cell_names
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.evidence.simultaneous import FAMILY
from tests.studies.point_study_helpers import primary_rows

SLUG = "band-t-reference-stochastic"
SEED = 20277931
RESAMPLING_SEED = 20277932
SCENARIO = "static_and_stochastic_plans"
#: The 13 pointwise coverages all pass their floor with probability at least .98 when each is .93,
#: the least that ``canonical-categorical-ltmle`` recorded on this law.  At 1,000 replicates a
#: coverage of .94 would leave the study short of its pass probability.
PRIMARY_REPLICATES = 2_800
PRIMARY_N = STOCHASTIC_CELL.n
STATIC_PLANS = ("low", "standard", "high", "step_down", "respond")
PLANS = (*STATIC_PLANS, *engine.STOCHASTIC_PLANS)
REFERENCE = "low"
#: The 13 estimates of the fit, which are the members of its band.
ESTIMANDS = (
    *(f"ey_regimen[{plan}]" for plan in PLANS),
    *(f"ate_regimen[{plan} vs {REFERENCE}]" for plan in PLANS if plan != REFERENCE),
)

#: The pilot's replicates, its stream and its committed reading.
PILOT_REPLICATES = 2_000
PILOT_STREAM = "band-t-reference-stochastic/pilot"
PILOT_PATH = ROOT / "tests" / "studies" / "band_t_reference_stochastic_pilot.csv"
CELLS = (STOCHASTIC_CELL,)
#: The declared replicates: the size of ``band-t-reference``.  The design test recomputes the
#: probability that the whole study passes at this size from the committed pilot.
REPLICATES = 5_600
#: The paired gain has no declared value: it is reported with its interval.
REFERENCE_THRESHOLDS: dict[str, float | None] = {STOCHASTIC_CELL.label: None}
PROPERTY_CELLS = {FAMILY: cell_names(STOCHASTIC_CELL)}

STUDY = StudyRecord(
    name="per-estimate t reference band over stochastic plans",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "band_t_reference_stochastic",
    document="docs/technical-reference/method-evidence/band-t-reference-stochastic.md",
    anchor="per-estimate-t-reference-band-over-stochastic-plans",
    scenarios={SCENARIO: ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-band-t-reference-stochastic",
    reference=None,
    failure_bound={"cleverly-band-t-reference-stochastic": 0.01},
    modules=tuple(
        sorted(
            {
                *main_study.MODULES,
                "tests/studies/band_t_reference_stochastic.py",
                "tests/studies/band_t_reference_stochastic_properties.py",
            }
        )
    ),
    runner_module="tests.studies.band_t_reference_stochastic",
    properties_module="tests.studies.band_t_reference_stochastic_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="gated",
    property_artifacts=(engine.DIAGNOSTICS_FILE,),
)

DECLARATION = Declaration(
    record=STUDY,
    cells=CELLS,
    replicates=REPLICATES,
    pilot_stream=PILOT_STREAM,
    pilot_path=PILOT_PATH,
    smoke_labels=(STOCHASTIC_CELL.label,),
    reference_thresholds=REFERENCE_THRESHOLDS,
    pilot_replicates=PILOT_REPLICATES,
)

CONFIGURATION = {
    "fit": (
        "LTMLE(n_folds=1, learner_folds=2, g_bounds=(1e-8, 1), max_iter=100, tol=1e-10, "
        "random_state=0), quasibinomial GLM node regressions, the law's own mechanism"
    ),
    "law": "the two-node, three-level law of tests/discrete_law_longitudinal_multivalue.py",
    "plans": {"static": STATIC_PLANS, "stochastic": engine.STOCHASTIC_PLANS},
    "band_rule": main_study.CONFIGURATION["band_rule"],
    "cell": {"source": STOCHASTIC_CELL.source, "n": STOCHASTIC_CELL.n},
    "pilot": f"{PILOT_REPLICATES} replicates on stream {PILOT_STREAM!r}",
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample of the shared law from an explicit seed."""
    if scenario != SCENARIO:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return engine.shape(STOCHASTIC_CELL.source).draw(n, seed)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], replicate: int
) -> list[dict[str, Any]]:
    """The pointwise rows of one replication, for every estimate of the fit."""
    result = engine.shape(STOCHASTIC_CELL.source).fit(frame)
    if set(result.estimates) != set(ESTIMANDS):
        raise AssertionError(f"the primary fit reported {tuple(result.estimates)}")
    return primary_rows(
        result=result,
        truth=truth,
        implementation=STUDY.implementation,
        scenario=SCENARIO,
        replicate=replicate,
        estimands=ESTIMANDS,
        n=len(frame),
    )


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    _, replicate, _ = key
    frame, truth = drawn
    return cleverly_rows(frame, truth, replicate)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    outcomes = replication.fit_primary(
        [(SCENARIO, index, n) for index in range(replicates)],
        _replicate,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])
