r"""Declared evidence for the incremental mediation effects under a slowly learned ``g``
(plan X5 5.4, the ``g_slow`` ladder): a reporting study.

The subject is the estimator of :mod:`tests.studies.mediation_incremental` on law ``S`` with a
treatment model learned at a slow rate along a declared direction:
:math:`\hat g = \operatorname{expit}(\operatorname{logit} g - t_n \cdot 2 W_1 W_2)`,
:math:`t_n = 0.84 (n / 500)^{-r}` (:class:`~tests.studies._mediation_incremental_law.SlowG`),
with the bound ``5 / (sqrt(n) log n)`` at each ``n``.  It makes no claim about condition C4 of
plan 2.5.  The rungs (:data:`~tests.studies.mediation_incremental.SLOW_G_RUNGS`): r = 1/3 at
n = 500, 2000 and 8000, and r = 1/5 at 2000 and 8000; the n = 500 rung is shared, since both
rates give t = 0.84 there.  Every rung at one ``n`` is fitted on the same draw.

**Family** ``slow_g_coverage``, :data:`REPLICATES` draws a size: one row per rung and effect.
Each r = 1/3 row is gated on its coverage: the 99% Clopper-Pearson lower end at or above
:data:`~tests.studies.mediation_incremental_sizing.SLOW_G_FLOOR` (0.90), the positive rung of
``contraction_verdicts``.  The r = 1/5 rows are readings: at n <= 8000 their bias limit stays
far below detection and the ladder cannot tell the rates apart (plan 2.5).  Every row publishes
its bias, read against its large-n limit in :data:`SLOW_G_LIMITS` (for reference: a ``g``
cell's finite-n bias carries the pseudo-regressions' estimation error times the ``g`` error,
which no limit gives) and the ipsi-1 pilot.  No row gates on its bias or its SE ratio.

**Reading, declared before the run** (plan 5.4, 5.6).  The study publishes under
``reporting``, so a red rung is published red and blocks nothing.  The contract's slow-g
sentence (:data:`SLOW_G_SENTENCE`) is claimed only when the pilot's predictive pass of every
r = 1/3 row is at least 0.99 (:data:`SLOW_G_CLAIMED`, pinned to ``classify``): the ipsi-1
pilot (``tests/studies/mediation_incremental_pilot_gslow.csv``) reads SE ratios of 0.87 to 0.93
on de and ie at n = 500 and predictive passes of 0.26 to 0.93, so the sentence is not claimed,
and :func:`slow_g_sentence` states it after no run, however the run reads.  The n = 500 rung's
six rows are predicted to pass together with about 0.06, so a red n = 500 rung is the likely
reading: it is the finite-sample SE shortfall of plan 5.4 (the pilot's truth cell on the same
draws reads SE ratios of 0.90 to 0.94 on de and ie at n = 500), not a learner-rate defect.  A
red rung at n = 2000 or 8000 is diagnosed against the pilot's truth cell at that n (SE ratios
0.97 to 1.02 and 0.96 to 1.00).  A red rung is owned by ``X5-slow-g``, added with its claim in
``red_cells.CLAIMS`` in the PR that registers the result.

The primary phase fits the n = 2000 r = 1/3 rung, :data:`PRIMARY_REPLICATES` draws, on its own
seed, and is a reported scenario (``reported_scenarios``): its rows publish bias, coverage and
the SE ratio and gate nothing, since the rung's bias carries the g+p term no limit gives
(``te[2]`` reads +0.19 own SD on the pilot).  There is no comparator.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _mediation_incremental_law as law
from tests.studies import _mediation_static_law as static
from tests.studies import mediation_incremental as main
from tests.studies import mediation_incremental_sizing as sizing
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SLUG = "mediation-incremental-slow-g"
#: The record's seeds, used by no other module (checked 2026-12-02).
SEED = 20261343
RESAMPLING_SEED = 20261344
LAW = main.SLOW_G_LAW
FAMILY = "slow_g_coverage"
#: Each size's draws (plan 5.4).
REPLICATES = sizing.ROBUSTNESS_R
PRIMARY_REPLICATES = 400
PRIMARY_N = 2_000
PRIMARY_CELL = law.slow_g_cell(PRIMARY_N, main.SLOW_G_GATED_RATE)
FAILURE_BOUND = 0.01
STREAMS = {"slow_g": main.STREAMS["g_slow"], "primary": "x5i-gslow-primary"}
#: Each rung's large-n limit under the shipped engine, the effects of
#: :data:`~tests.studies.mediation_incremental.EFFECT_LABELS` minus the truth in efficient SD at
#: the rung's n: the in-sample fit on the law's quadrature with ``g`` at ``SlowG(t_n)`` and the
#: bound at that n.  For reference only; the design test recomputes them.
SLOW_G_LIMITS = {
    (500, "gt0.840"): (-0.014, -0.010, -0.040, 0.012, 0.009, 0.039),
    (2_000, "gt0.529"): (-0.020, -0.014, -0.057, 0.018, 0.014, 0.060),
    (8_000, "gt0.333"): (-0.025, -0.017, -0.071, 0.024, 0.019, 0.080),
    (2_000, "gt0.637"): (-0.023, -0.016, -0.066, 0.020, 0.015, 0.067),
    (8_000, "gt0.482"): (-0.037, -0.026, -0.105, 0.034, 0.026, 0.112),
}
#: Whether the contract may state :data:`SLOW_G_SENTENCE` (plan 5.4): ``classify`` of the
#: committed pilots says no; the design test pins it there.
SLOW_G_CLAIMED = False
SLOW_G_SENTENCE = (
    "With g learned at the n^(-1/3) rate along the declared direction, the intervals keep "
    "coverage at or above 0.90 at n <= 8000."
)


def gated(n: int, cell: str) -> bool:
    """Whether the rung ``cell`` at ``n`` carries a coverage verdict (r = 1/3)."""
    return abs(main.slow_g_rate(n, cell) - main.SLOW_G_GATED_RATE) < 1e-12


def rung_cell(n: int, cell: str, effect: str) -> str:
    """The cell name of one rung row."""
    return f"{LAW}_{main.EFFECT_SHORT[effect]}__{cell}_n{n}"


PROPERTY_CELLS = {
    FAMILY: tuple(
        rung_cell(n, cell, effect)
        for n in main.SLOW_G_SIZES
        for cell in main.slow_g_cells(n)
        for effect in main.EFFECT_LABELS
    )
}

SCENARIOS = {LAW: tuple(main.EFFECT_SHORT.values())}

STUDY = StudyRecord(
    name="incremental mediation effects under a slowly learned treatment model",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "mediation_incremental_slow_g",
    document="docs/technical-reference/method-evidence/incremental-mediation-effects-slow-g.md",
    anchor="incremental-mediation-effects-under-a-slowly-learned-treatment-model",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    nuisance_count=7,
    margins=Margins(),
    implementation="cleverly-mediation-incremental-slow-g",
    reference=None,
    failure_bound={"cleverly-mediation-incremental-slow-g": FAILURE_BOUND},
    modules=(
        "tests/studies/mediation_incremental_slow_g.py",
        "tests/studies/mediation_incremental_slow_g_properties.py",
        "tests/studies/mediation_incremental.py",
        "tests/studies/mediation_incremental_sizing.py",
        "tests/studies/mediation_static_sizing.py",
        "tests/studies/_mediation_incremental_law.py",
        "tests/studies/_mediation_static_law.py",
        "src/cleverly/estimators/mediation.py",
        "src/cleverly/estimators/_mediation_nuisance.py",
        "src/cleverly/estimators/_mediation_targeting.py",
        "src/cleverly/data/mediation_data.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.mediation_incremental_slow_g",
    properties_module="tests.studies.mediation_incremental_slow_g_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
    reported_scenarios=frozenset({LAW}),
)

CONFIGURATION = {
    "law": LAW,
    "estimator": main.CONFIGURATION["estimator"].replace(
        f"g_bounds={law.BOUND:.6g} (5 / (sqrt(n) log n) at n = 2000)",
        "g_bounds=5 / (sqrt(n) log n) at each rung's n",
    ),
    "learners": {
        **main.CONFIGURATION["learners"],
        "g": "SlowG: expit(logit g - t_n * 2 W1 W2), t_n = 0.84 (n / 500)^(-r)",
    },
    "rungs": [{"n": n, "rate": rate, "t": law.slow_g_t(n, rate)} for n, rate in main.SLOW_G_RUNGS],
    "fit_seed": "stream_seed(record, '<stream>-fit', law, 'n<n>', replicate) % 2**31",
}


def slow_g_sentence(summary: pd.DataFrame) -> str | None:
    """The contract's slow-g sentence when it is claimed and every gated rung row passed."""
    if not SLOW_G_CLAIMED:
        return None
    rows = summary.loc[(summary["property"] == FAMILY) & (summary["role"] == "positive")]
    if rows.empty or not bool(rows["passed"].astype(bool).all()):
        return None
    return SLOW_G_SENTENCE


def fit_rung(frame: pd.DataFrame, n: int, cell: str, seed: int) -> Any:
    """One rung's fit on ``frame``: the declared estimator with the bound at ``n``."""
    model = law.LAWS[LAW]
    estimator = law.engine(model, cell, seed=seed, bound=law.bound_at(n))
    return estimator.fit(static.mediation_data(model, frame))


# ----------------------------------------------------------------------- the primary phase


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample of ``scenario`` from an explicit seed, and its truths."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    reference = main.truths(scenario)
    frame = law.LAWS[scenario].draw(n, seed)
    return frame, {k: reference[main.ENGINE[k]] for k in SCENARIOS[scenario]}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Primary replicate ``replicate`` of ``scenario``, from this study's own seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    seed = stream_seed(record, f"{STREAMS['primary']}-fit", scenario, replicate) % (2**31)
    result = fit_rung(frame, n, PRIMARY_CELL, seed)
    rows = main.primary_rows(result, scenario, replicate, n, record)
    keep = set(SCENARIOS[scenario])
    return [row for row in rows if row["estimand"] in keep]


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    scenario, replicate, size = key
    return law.LAWS[scenario].draw(size, replicate_seed(record, scenario, replicate))


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    """Draw and fit every primary replication of ``record``."""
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
    rows = pd.DataFrame([row for fitted in outcomes.kept for row in fitted])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])
