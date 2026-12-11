"""Declared evidence for the X130 Part D learner checks on the remaining families.

The study ``learner-assessment-families`` measures the places where Part D claims a flag rate or
a separation: the history test of the mediation mechanisms and the mediation ladder (law S), the
continuous-survival propensity's history test and its ladder (law CS), and the history test of
a point fit's propensity (Part A's law L1). It validates the tools, not the learners (X130
plan-D rev D3, section 5, plans repository). Every other Part D row runs with exact wiring tests
and no rate claimed.

**Status.** Registered with the artifacts of its declared run at ``a21bc432a8`` (four shards,
merged; the full regeneration under the window fit), under ``reporting``. The laws, pipelines,
cells, counts, seeds and rules are fixed here,
in :mod:`tests.studies.learner_assessment_families_properties` and in
:mod:`tests.studies._learner_assessment_families_rules`, and
:mod:`tests.unit.test_learner_assessment_families_design` pins them. The screen and then the
pilot ran first (plan 5.4) and filled :data:`SCREEN_RECORD` and :data:`PILOT_RECORD` before the
declared run; every gated rule passed, and the evidence page is
``docs/technical-reference/method-evidence/learner-assessment-families.md``.

**The laws** (:mod:`tests.studies._learner_assessment_families_laws`): law S at ``n = 2000``
(ten folds), law CS at ``n = 1000`` (five folds), law L1 at ``n = 1000``. Rates are quoted at
these laws, sizes and covariate counts and nowhere else (plan 5.1, the scope caps).

**The pipelines** (plan 5.2): P-ok-M, P-hdrop, P-hSL, P-bSL, P-ins-M, P-bslow and oracle-M on
law S; P-ok-CS, P-gdrop-CS, P-gSL-CS, the P-se-CS candidates and oracle-CS on law CS; P-ok-L1,
P-gdrop-L1, P-gSL-L1 and oracle-L1 on law L1.

**Cells** (plan 5.3; :mod:`tests.studies._learner_assessment_families_cells`). Each kind of key
is one property family (:data:`FAMILIES`).

- ``history``: C-M1 (P-ok-M, P-hSL, P-hdrop with K1 and K2), C-S1 (P-ok-CS, P-gSL-CS,
  P-gdrop-CS with K3 and K4) and C-P1 (P-ok-L1, P-gSL-L1, P-gdrop-L1 with K5, K5' and K6),
  200 data sets each, through ``learners(checks=("history", "calibration"))``. G2, G6, G10
  gated; the guards G3a, G7a, G11a gated when the pilot caps them; K1 to K6 gated to fail.
- ``history_small``: P-hdrop at ``n = 1000`` on 200 data sets, a printed line on how the
  detection depends on ``n`` (implementation review D2: the fast-tier witness flagged 45 of 60
  data sets at ``n = 1000`` and all 60 at ``n = 2000``). Never gated; G2 is read at 2,000.
- ``oracle``: oracle-M, oracle-CS and oracle-L1, 1,000 data sets each, the true mechanisms
  fitted as learners and read through ``learners()``. G1, G5, G8 gated.
- ``ladder``: C-M2 (P-ok-M, P-ins-M, and P-bSL printed) and C-S3 (P-ok-CS and the screen's
  P-se-CS), 200 each, at the 0.7 rung with 120 refits. G4 and G9 gated by the pilot (G9 also by
  its entry); G4', G9' exact.
- ``drift``: C-M3 (P-ok-M, P-bslow) and C-S2 (P-ok-CS), 50 each. Printed.
- ``direct``: the direct simulations, ``R = 1000`` per pipeline with the nuisance errors (M2).
  P-ok-M's are the primary phase's rows (n3): the primary phase fits P-ok-M's ``ide`` on 1,000
  draws, and P-ok-M's nuisance errors for M2 come from its 200 C-M1 fits.

**Stages.** The screen (plan 5.4, "C-S3 screen") fits each P-se-CS candidate's direct
simulation at ``R = 200``; its verdict fills :data:`SCREEN_RECORD`. The pilot runs the pilot's
counts with the screened candidate and fills :data:`PILOT_RECORD`. The declared run refuses to
start while either is empty.

**Red reading** (declared before the run). A red rule is a defect suspect until diagnosed. A
defect is fixed and the study re-runs under a fresh declaration. A red with no defect goes to
``reporting`` with an owner, and the docs state the measured rates. No threshold, count, law,
pipeline or seed moves after a verdict is seen.

**Running.** ``tests/canonical/learner_assessment_families/regenerate.py`` runs the screen,
the pilot and their smokes, and the declared run and its shards, all through
:func:`tests.studies.evidence.replication.fit_properties`, which keeps a checkpoint per key, so
a stopped run resumes where it stopped.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learner_assessment_families_cells as cells
from tests.studies import _learner_assessment_families_laws as laws
from tests.studies import _learner_assessment_families_rules as rules
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

#: The study's seed root. Every declared data set, tool draw and refit seed derives from it.
SEED = 20271341
RESAMPLING_SEED = 20271342
#: Seeds below this are the unit tests' (small integers), so a stream seed there is re-drawn.
PROBE_SEED_FLOOR = 100_000
#: The probes' seeds (``d-probe/``: 9,100,000 + i to 9,700,000 + i; review D1's 9,400,000 + i),
#: re-drawn as well, so no stream reuses a probe seed (plan 5.3, "Seeds").
PROBE_SEED_RANGE = (9_100_000, 9_800_000)

SCREEN = "screen"
PILOT = "pilot"
DECLARED = "declared"
#: The stream of a smoke, which never fits a screen, pilot or declared data set.
SMOKE = "smoke"
STAGES = (SCREEN, PILOT, DECLARED)
#: The labelled streams (plan 5.3, "Seeds").
STREAMS = ("screen", "pilot", "cells", "oracle", "direct", "smoke")

#: The kinds of key, each one data set (or one draw) of one cell.
KINDS = ("history", "history_small", "oracle", "ladder", "drift", "direct")
#: Each kind's property family.
FAMILIES: Mapping[str, str] = {kind: f"families_{kind}" for kind in KINDS}

#: The pipelines of each history cell (plan 5.3).
HISTORY: Mapping[str, tuple[str, ...]] = {
    "C-M1": ("P-ok-M", "P-hSL", "P-hdrop"),
    "C-S1": ("P-ok-CS", "P-gSL-CS", "P-gdrop-CS"),
    "C-P1": ("P-ok-L1", "P-gSL-L1", "P-gdrop-L1"),
}
ORACLES: tuple[str, ...] = tuple(cells.ORACLES.values())
#: The printed size of P-hdrop's second history line.
SMALL_N = 1_000

SEPARATION_SETS = rules.SEPARATION_SETS
ORACLE_SETS = rules.ORACLE_SETS
DRIFT_SETS = 50
DIRECT_DRAWS = 1_000
PRIMARY_DRAWS = 1_000
#: The screen's and the pilot's direct simulations.
SCREEN_DRAWS = 200
PILOT_DIRECT_DRAWS = 200


@dataclass(frozen=True)
class ScreenRecord:
    """The P-se-CS screen's figures (plan 5.4), filled from its verdicts before the pilot.

    Parameters
    ----------
    ratios : mapping
        Each candidate's SE ratio at ``R = 200``.
    chosen : str or None
        The candidate by the declared rule (:func:`rules.se_candidate`); ``None`` when none
        reads below 0.90, which makes G9 printed.
    """

    ratios: Mapping[str, float]
    chosen: str | None


#: The screen's record. The pilot refuses to start without one (:func:`require_screen_record`).
#: Filled from the screen run at 42ffad19 (``tests/canonical/learner_assessment_families/
#: screen/``): no candidate reads below 0.90, so no P-se-CS joins C-S3 and G9 has no pipeline.
SCREEN_RECORD: ScreenRecord | None = ScreenRecord(
    ratios={
        "P-se-CS-i": 1.0448053192399425,
        "P-se-CS-ii": 10.87575988930069,
        "P-se-CS-iii": 5.846833455488704,
    },
    chosen=None,
)


@dataclass(frozen=True)
class PilotRecord:
    """The figures the pilot sets, filled from the pilot's verdicts before the declaration.

    Parameters
    ----------
    c1 : int or None
        G3a's cap (``None``: printed).
    c2 : int or None
        G7a's cap (``None``: printed).
    c3 : int or None
        G11a's cap (``None``: printed).
    g4 : float
        G4's predictive pass probability at 200 data sets each.
    g9 : float or None
        G9's predictive pass probability (``None`` when the screen chose no candidate).
    k5_replaced : bool
        Whether K5' replaces K5 (plan 5.3, K5's declared response).
    separations : mapping
        Each detection gate's pilot counts, ``(failing, total), (comparison, total)``.
    labels : mapping
        M2's label of each adaptive pipeline at the pilot's ``R = 200``.
    """

    c1: int | None
    c2: int | None
    c3: int | None
    g4: float
    g9: float | None
    k5_replaced: bool
    separations: Mapping[str, tuple[tuple[int, int], tuple[int, int]]]
    labels: Mapping[str, bool]


#: The pilot's record. The declared run refuses to start without one
#: (:func:`require_pilot_record`).
#: Filled from the two-shard pilot at 1f2cac59, merged into
#: ``tests/canonical/learner_assessment_families/pilot/``: no stop rule fired, no key was lost,
#: and the family product is 0.986.
PILOT_RECORD: PilotRecord | None = PilotRecord(
    c1=40,
    c2=27,
    c3=27,
    g4=0.9999656606135983,
    g9=None,
    k5_replaced=False,
    separations={"G2": ((40, 40), (0, 40)), "G6": ((40, 40), (0, 40)), "G10": ((40, 40), (0, 40))},
    labels={"P-hSL": False, "P-bSL": True, "P-gSL-CS": True, "P-gSL-L1": True},
)
#: Where the screen's and the pilot's records are committed.
PILOT_DIRECTORY = ROOT / "tests" / "canonical" / "learner_assessment_families" / "pilot"

#: Why the pilot does not start while :data:`SCREEN_RECORD` is empty.
SCREEN_FIRST = (
    "refused: the pilot follows the P-se-CS screen (plan 5.4); run the screen, read its verdicts "
    "and fill SCREEN_RECORD first"
)
#: Why the declared run does not start while :data:`PILOT_RECORD` is empty.
PILOT_FIRST = (
    "refused: the declared run follows the pilot (plan 5.4); run the pilot, read its verdicts "
    "and fill PILOT_RECORD first"
)


def require_screen_record() -> ScreenRecord:
    """The screen's record, or ``SystemExit`` while it is empty."""
    if SCREEN_RECORD is None:
        raise SystemExit(SCREEN_FIRST)
    return SCREEN_RECORD


def require_pilot_record() -> PilotRecord:
    """The pilot's record, or ``SystemExit`` while it (or the screen's) is empty."""
    require_screen_record()
    if PILOT_RECORD is None:
        raise SystemExit(PILOT_FIRST)
    return PILOT_RECORD


def chosen_candidate(record: ScreenRecord | None = None) -> str | None:
    """The screened P-se-CS candidate, or ``None`` (no screen yet, or none qualified)."""
    found = SCREEN_RECORD if record is None else record
    return None if found is None else found.chosen


#: Data sets per (kind, pipeline) of the declared run (plan 5.3), without the screened
#: candidate's ladder (:func:`declared_counts` adds it).
DECLARED_COUNTS: Mapping[tuple[str, str], int] = {
    **{("history", p): SEPARATION_SETS for group in HISTORY.values() for p in group},
    ("history_small", "P-hdrop"): SEPARATION_SETS,
    **{("oracle", p): ORACLE_SETS for p in ORACLES},
    ("ladder", "P-ok-M"): SEPARATION_SETS,
    ("ladder", "P-ins-M"): SEPARATION_SETS,
    # Printed (Q4): an adaptive cross-fitted outcome regression's ladder.
    ("ladder", "P-bSL"): SEPARATION_SETS,
    ("ladder", "P-ok-CS"): SEPARATION_SETS,
    ("drift", "P-ok-M"): DRIFT_SETS,
    ("drift", "P-bslow"): DRIFT_SETS,
    ("drift", "P-ok-CS"): DRIFT_SETS,
}
#: The declared direct simulations at each law's size; P-ok-M's are the primary phase (n3), and
#: the screened candidate's are added by :func:`declared_direct`.
DIRECT_PIPELINES: tuple[str, ...] = (
    "P-hdrop",
    "P-hSL",
    "P-bSL",
    "P-ins-M",
    "P-bslow",
    "P-ok-CS",
    "P-gdrop-CS",
    "P-gSL-CS",
    "P-ok-L1",
    "P-gdrop-L1",
    "P-gSL-L1",
)

#: The pilot's data sets per (kind, pipeline) (plan 5.4), without the screened candidate.
PILOT_COUNTS: Mapping[tuple[str, str], int] = {
    **{("history", p): rules.PILOT_SETS for group in HISTORY.values() for p in group},
    **{("oracle", p): rules.PILOT_ORACLE_SETS for p in ORACLES},
    ("ladder", "P-ok-M"): rules.PILOT_SETS,
    ("ladder", "P-ins-M"): rules.PILOT_SETS,
    ("ladder", "P-bSL"): rules.PILOT_SETS,
    ("ladder", "P-ok-CS"): rules.PILOT_SETS,
}
#: The pilot's direct simulations at ``R = 200``: every entry pipeline (P-ok-M, P-bSL,
#: P-ok-CS) and every pipeline M2's labels read.
PILOT_DIRECT: tuple[str, ...] = (
    "P-ok-M",
    "P-hSL",
    "P-bSL",
    "P-ok-CS",
    "P-gSL-CS",
    "P-ok-L1",
    "P-gSL-L1",
)


def _size(pipeline: str) -> int:
    return laws.SIZES[laws.law_of(pipeline)]


def declared_counts(screen: ScreenRecord | None = None) -> dict[tuple[str, str], int]:
    """The declared run's counts, with the screened candidate's ladder at 200."""
    counts = dict(DECLARED_COUNTS)
    chosen = chosen_candidate(screen)
    if chosen is not None:
        counts[("ladder", chosen)] = SEPARATION_SETS
    return counts


def declared_direct(screen: ScreenRecord | None = None) -> dict[tuple[str, int], int]:
    """The declared direct simulations, with the screened candidate's G9 entry."""
    names = list(DIRECT_PIPELINES)
    chosen = chosen_candidate(screen)
    if chosen is not None:
        names.append(chosen)
    return {(name, _size(name)): DIRECT_DRAWS for name in names}


def counts_of(stage: str) -> dict[tuple[str, str], int]:
    """Keys per (kind, pipeline) of ``stage``; a direct simulation's pipeline is ``name@n``."""
    if stage == SCREEN:
        counts: dict[tuple[str, str], int] = {}
        direct = {(name, _size(name)): SCREEN_DRAWS for name in laws.SE_CANDIDATES}
    elif stage == PILOT:
        counts = dict(PILOT_COUNTS)
        chosen = chosen_candidate()
        if chosen is not None:
            counts[("ladder", chosen)] = rules.PILOT_SETS
        direct = {(name, _size(name)): PILOT_DIRECT_DRAWS for name in PILOT_DIRECT}
    elif stage == DECLARED:
        counts = declared_counts()
        direct = declared_direct()
    else:
        raise ValueError(f"unknown stage {stage!r}")
    for (pipeline, n), draws in direct.items():
        counts[("direct", f"{pipeline}@{n}")] = draws
    return counts


def _error_cells(pipeline: str) -> tuple[str, ...]:
    roles = laws.PIPELINES[pipeline].roles
    return (
        *(f"{pipeline}__error[{role}]" for role in roles),
        *(f"{pipeline}__calslope[{role}]" for role in roles),
    )


def cell_names(kind: str, pipeline: str) -> tuple[str, ...]:
    """The cells one key of ``(kind, pipeline)`` writes, the first its fit set."""
    if kind == "history":
        controls = tuple(f"{pipeline}__{name}" for name in cells.CONTROLS.get(pipeline, {}))
        base = (f"{pipeline}__history", f"{pipeline}__family", f"{pipeline}__slope")
        return (*base, *controls, *_error_cells(pipeline))
    if kind == "history_small":
        return (f"{pipeline}__history_n{SMALL_N}",)
    if kind == "oracle":
        return (f"{pipeline}__target", f"{pipeline}__family")
    if kind == "ladder":
        return (f"{pipeline}__upward", f"{pipeline}__downward", f"{pipeline}__scaled")
    if kind == "drift":
        return (f"{pipeline}__delta_half",)
    if kind == "direct":
        name, n = pipeline.split("@")
        return (f"{name}__n{n}", *_error_cells(name))
    raise ValueError(f"unknown kind {kind!r}")


def _property_cells() -> dict[str, tuple[str, ...]]:
    found: dict[str, list[str]] = {}
    for kind, pipeline in counts_of(DECLARED):
        found.setdefault(FAMILIES[kind], []).extend(cell_names(kind, pipeline))
    return {family: tuple(names) for family, names in found.items()}


#: Every property family's cells in the declared run.
PROPERTY_CELLS: Mapping[str, tuple[str, ...]] = _property_cells()

#: The primary phase (n3): P-ok-M's ``ide`` on law S against the quadrature truth; its rows are
#: P-ok-M's direct simulation.
PRIMARY_SCENARIO = "S"
SCENARIOS = {PRIMARY_SCENARIO: (laws.MEDIATION_ESTIMAND,)}
PRIMARY_REPLICATES = PRIMARY_DRAWS
N = laws.MEDIATION_N
#: The row count of every primary fit, as the shared driver reads it.
PRIMARY_N = N

STUDY = StudyRecord(
    name="learner-assessment readings on the remaining families",
    slug="learner-assessment-families",
    artifacts=ROOT / "tests" / "canonical" / "learner_assessment_families",
    document="docs/technical-reference/method-evidence/learner-assessment-families.md",
    anchor="learner-assessment-readings-on-the-remaining-families",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-learner-assessment-families",
    reference=None,
    failure_bound={"cleverly-learner-assessment-families": 0.01},
    modules=(
        "tests/studies/learner_assessment_families.py",
        "tests/studies/learner_assessment_families_properties.py",
        "tests/studies/_learner_assessment_families_cells.py",
        "tests/studies/_learner_assessment_families_laws.py",
        "tests/studies/_learner_assessment_families_rules.py",
        "tests/studies/_learner_assessment_dose_rules.py",
        "tests/studies/_learner_assessment_laws.py",
        "tests/studies/_learner_assessment_longitudinal_laws.py",
        "tests/studies/_learner_assessment_longitudinal_rules.py",
        "tests/studies/_learner_assessment_rules.py",
        "tests/studies/_mediation_static_law.py",
        "tests/studies/continuous_survival_law.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.learner_assessment_families",
    properties_module="tests.studies.learner_assessment_families_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=("printed.csv",),
    publication_policy="reporting",
)

CONFIGURATION = {
    "sizes": dict(laws.SIZES),
    "small_n": SMALL_N,
    "ladder": list(cells.LADDER),
    "ladder_refits": cells.LADDER_REFITS,
    "se_scale": cells.SE_SCALE,
    "counts": {f"{kind}/{pipeline}": count for (kind, pipeline), count in DECLARED_COUNTS.items()},
    "direct": dict.fromkeys(DIRECT_PIPELINES, DIRECT_DRAWS),
    "candidates": list(laws.SE_CANDIDATES),
}


# ---- seeds -------------------------------------------------------------------------------------


def _off_probes(seed: int) -> bool:
    low, high = PROBE_SEED_RANGE
    return seed >= PROBE_SEED_FLOOR and not low <= seed < high


def seed_of(stream: str, *labels: str | int) -> int:
    """The seed of ``labels`` on ``stream``: a hash under :data:`SEED`, off the probes' seeds."""
    if stream not in STREAMS:
        raise ValueError(f"unknown stream {stream!r}")
    attempt = 0
    while True:
        parts = (stream, *labels, *(("retry", attempt) * bool(attempt)))
        digest = hashlib.blake2b("\x1f".join(map(str, parts)).encode(), digest_size=8).digest()
        sequence = np.random.SeedSequence(entropy=SEED, spawn_key=(int.from_bytes(digest, "big"),))
        seed = int(sequence.generate_state(1)[0] % (2**31 - 1))
        if _off_probes(seed):
            return seed
        attempt += 1


def _stream(stage: str, kind: str) -> str:
    if stage in (SCREEN, PILOT, SMOKE):
        return stage
    if stage != DECLARED:
        raise ValueError(f"unknown stage {stage!r}")
    if kind in ("oracle", "direct"):
        return kind
    return "cells"


def data_seed(stage: str, kind: str, pipeline: str, index: int) -> int:
    """The data set's seed. A pipeline's data sets are shared across its cells (C-M1, C-M2 and
    C-M3 read P-ok-M's), as in Part C; the oracles, P-hdrop's ``n = 1000`` line and the direct
    simulations keep their own groups."""
    group = kind if kind in ("oracle", "direct", "history_small") else "cells"
    return seed_of(_stream(stage, kind), "data", group, pipeline, index)


def tool_seed(stage: str, kind: str, pipeline: str, index: int) -> int:
    """The tool's own ``random_state`` on that data set."""
    return seed_of(_stream(stage, kind), "tool", kind, pipeline, index)


def draw_seed(stage: str, pipeline: str, index: int) -> int:
    """The seed of draw ``index`` of a direct simulation (``pipeline`` is ``name@n``)."""
    return seed_of(_stream(stage, "direct"), "draw", pipeline, index)


# ---- one key -----------------------------------------------------------------------------------


def sample(stage: str, kind: str, pipeline: str, index: int) -> dict[str, Any]:
    """The readings of one key: one data set of one cell, or one draw of a direct simulation."""
    seed = data_seed(stage, kind, pipeline, index)
    tool = tool_seed(stage, kind, pipeline, index)
    if kind == "history":
        return cells.history_sample(pipeline, seed, tool_seed=tool)
    if kind == "history_small":
        return cells.history_sample(pipeline, seed, tool_seed=tool, n=SMALL_N)
    if kind == "oracle":
        law = next(law for law, name in cells.ORACLES.items() if name == pipeline)
        return cells.oracle_sample(law, seed, tool_seed=tool)
    if kind == "ladder":
        return cells.ladder_sample(pipeline, seed, tool_seed=tool)
    if kind == "drift":
        return cells.drift_sample(pipeline, seed, tool_seed=tool)
    if kind == "direct":
        name, n = pipeline.split("@")
        return cells.direct_sample(name, draw_seed(stage, pipeline, index), int(n))
    raise ValueError(f"unknown kind {kind!r}")


# ---- budget ------------------------------------------------------------------------------------

#: Declared seconds per fit at the law's size (plan 5.5, ``d-probe/results.json``; P-ok-CS's
#: interaction Cox at the probe's 3.9 s until the pilot times it; P-gSL-CS and the candidates
#: 5 s, P-gSL-L1 2 s, P-bslow 0.5 s assumed).
FIT_SECONDS: Mapping[str, float] = {
    "P-ok-M": 0.32,
    "P-hdrop": 0.32,
    "P-hSL": 8.9,
    "P-bSL": 3.3,
    "P-ins-M": 0.18,
    "P-bslow": 0.5,
    "oracle-M": 0.3,
    "P-ok-CS": 3.9,
    "P-gdrop-CS": 3.9,
    "P-gSL-CS": 5.0,
    "P-se-CS-i": 5.0,
    "P-se-CS-ii": 5.0,
    "P-se-CS-iii": 5.0,
    "oracle-CS": 3.9,
    "P-ok-L1": 1.0,
    "P-gdrop-L1": 1.0,
    "P-gSL-L1": 2.0,
    "oracle-L1": 1.0,
}
#: Fits per key beyond the base fit, and tool seconds per key beyond its fits.
EXTRA_FITS: Mapping[str, int] = {"ladder": cells.LADDER_REFITS, "drift": 80}
TOOL_SECONDS: Mapping[str, float] = {
    "history": 1.0,
    "history_small": 1.0,
    "oracle": 0.5,
    "ladder": 0.1,
    "drift": 0.5,
    "direct": 0.0,
}
#: The primary phase's seconds per draw (P-ok-M).
PRIMARY_SECONDS = FIT_SECONDS["P-ok-M"]


def key_seconds(kind: str, pipeline: str, rates: Mapping[str, float] | None = None) -> float:
    """The CPU seconds of one key at the declared (or the given) seconds per fit."""
    rate = dict(FIT_SECONDS if rates is None else {**FIT_SECONDS, **rates})
    if kind == "direct":
        name, n = pipeline.split("@")
        return rate[name] * int(n) / _size(name)
    base = rate[pipeline]
    if kind == "history_small":
        base *= SMALL_N / _size(pipeline)
    return base * (1 + EXTRA_FITS.get(kind, 0)) + TOOL_SECONDS[kind]


def budget(
    stage: str = DECLARED,
    rates: Mapping[str, float] | None = None,
    measured: Mapping[tuple[str, str], float] | None = None,
) -> dict[str, float]:
    """CPU-hours per kind and in total (the declared run with its primary phase): the declared
    seconds per fit, the given ``rates``, or the ``measured`` seconds per key of a (kind,
    pipeline) where a smoke timed it."""
    hours: dict[str, float] = {}
    for (kind, pipeline), count in counts_of(stage).items():
        seconds = (measured or {}).get((kind, pipeline))
        if seconds is None:
            seconds = key_seconds(kind, pipeline, rates)
        hours[kind] = hours.get(kind, 0.0) + count * seconds / 3600.0
    if stage == DECLARED:
        primary = (rates or {}).get("P-ok-M", PRIMARY_SECONDS)
        hours["primary"] = PRIMARY_REPLICATES * primary / 3600.0
    hours["total"] = sum(hours.values())
    return hours


# ---- the primary phase -------------------------------------------------------------------------


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one primary sample from an explicit seed for the published-seed audit."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return laws.draw("S", seed, n), {laws.MEDIATION_ESTIMAND: laws.truth("P-ok-M")}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one replication from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """P-ok-M's ``ide`` as one primary row."""
    result = laws.fit("P-ok-M", frame, seed)
    estimate = result[laws.MEDIATION_ESTIMAND]
    low, high = (float(value) for value in estimate.ci)
    reference = float(truth_map[laws.MEDIATION_ESTIMAND])
    return [
        {
            "implementation": STUDY.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": len(frame),
            "estimand": laws.MEDIATION_ESTIMAND,
            "truth": reference,
            "estimate": float(estimate.psi),
            "inference_estimate": float(estimate.psi),
            "std_error": float(estimate.std_error),
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= reference <= high),
            "initial_estimate": math.nan,
        }
    ]


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, index, n = key
    return draw_scenario(scenario, n, index)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, index, _ = key
    frame, truth_map = drawn
    return cleverly_rows(frame, truth_map, scenario, index, replicate_seed(STUDY, scenario, index))


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every primary replication; the declared count waits for the pilot."""
    if replicates == PRIMARY_REPLICATES:
        require_pilot_record()
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario in STUDY.scenarios for index in range(replicates)],
        _replicate,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


__all__ = [
    "CONFIGURATION",
    "DECLARED",
    "FAMILIES",
    "PILOT",
    "PILOT_RECORD",
    "PROPERTY_CELLS",
    "SCREEN",
    "SCREEN_RECORD",
    "SMOKE",
    "STUDY",
    "PilotRecord",
    "ScreenRecord",
    "budget",
    "cell_names",
    "chosen_candidate",
    "counts_of",
    "data_seed",
    "declared_counts",
    "draw_and_fit",
    "draw_from_seed",
    "draw_scenario",
    "key_seconds",
    "require_pilot_record",
    "require_screen_record",
    "sample",
    "seed_of",
    "tool_seed",
]
