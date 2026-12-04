"""Declared evidence for the X130 Part C learner checks on longitudinal fits.

The study ``learner-assessment-longitudinal`` validates the readings ``cleverly`` prints about a
user's nuisance learners on a longitudinal TMLE fit: the history test of a binary node
mechanism, the sequential-regression slopes, the per-node coverage and balance checks of a
continuous node, the subsample ladder and the drift check. It validates the tools, not the
learners (X130 plan-C rev C4, section 5, plans repository).

**Status.** Registered. The laws, pipelines, cells, counts, seeds and rules are fixed here, in
:mod:`tests.studies.learner_assessment_longitudinal_properties` and in
:mod:`tests.studies._learner_assessment_longitudinal_rules`, and
:mod:`tests.unit.test_learner_assessment_longitudinal_design` pins them. The pilot (plan 5.4)
ran at ``712deb24``: 4,120 keys, none lost, no stop rule fired. Its record is committed in
``tests/canonical/learner_assessment_longitudinal/pilot/`` and :data:`PILOT_RECORD` holds the
figures it gave (pilot review C). The declared run ran in four shards at ``b31ed819`` and every
gated rule passed; its artifacts are committed in
``tests/canonical/learner_assessment_longitudinal/``.

**The laws** (:mod:`tests.studies._learner_assessment_longitudinal_laws`). LC, end of study,
``T = 3``, binary treatment, monotone censoring, linear-Gaussian, with ``E[Y^always] = 2.18``,
``E[Y^never] = 0.20`` exactly and the IPSI target (odds x2 against the natural course) by a
declared Monte Carlo on stream ``ipsi_truth``. LM, ``T = 2``, continuous nodes, under
``Shift(0.5, cap=None)`` at both nodes, ``psi = 1.54`` exactly. ``n = 1000``.

**The pipelines** (plan 5.2): P-ok, P-ok-SDR, P-ok-SDR-SL, P-ok-IPSI, P-ok-SL, P-gSL, P-gdrop,
P-gdrop-IPSI, P-overfit, P-overfit-last, P-ins, P-slow on LC; P-dok, P-ddrop, P-rok, P-rdrop on
LM; and the oracles, the true node mechanisms, densities and ratios fed to ``_density_checks``.

**Cells** (plan 5.3; :mod:`tests.studies._learner_assessment_longitudinal_cells`). Each kind of
key is one property family (:data:`FAMILIES`).

- C1, the history test: P-ok, P-gSL and P-gdrop, 200 each, with K1 and K2 on P-gdrop's fits;
  1,000 oracle data sets of the six node models. G1, G2, G3a gated; G3 printed.
- C2, the slopes: C1's P-ok and P-gSL fits, P-ok-SL (the ladder's data sets), P-overfit and
  P-overfit-last, 200 each, P-ok-SDR on 4,000 (G4s) and P-ok-SDR-SL on 200 (4,000 when the
  pilot switches G4s to it); K3's companion fit on stream ``k3`` in each P-overfit key. G4a,
  G4s, G5 gated; G4 printed.
- C3, continuous nodes: P-dok and P-ddrop (density, with K4), P-rok and P-rdrop (balance, with
  K5), 200 each; 1,000 coverage-oracle and 4,000 balance-oracle data sets, with K6. G6, G7, G8,
  G9 gated.
- C4, the ladder at the 0.7 rung, 120 refits: P-ok-SL and P-ins, 200 each, P-ok-SDR on 100. G10
  gated by the pilot; G10' exact. P-ok's ladder on 200 data sets is printed, not gated: a valid
  pipeline's ladder rate (pilot review C, P1).
- C5, drift: P-ok and P-slow, 200 each. Printed.
- The direct simulations, 2,000 draws per pipeline at ``n = 1000`` and P-slow's at 4,000, one
  key per draw: each pipeline's status. The primary phase: P-ok's ``always`` against ``never``
  on 1,000 draws (:func:`draw_and_fit`), a sanity row no verdict reads.
- The unit witnesses of plan-C section 4 that the fast suite runs on fewer seeds (T4(c), T5(a),
  T5(c), T5(e), T5(g), T5(i)), at their declared counts on stream ``witness``
  (:mod:`tests.studies._learner_assessment_longitudinal_witnesses`). Each criterion is read at
  that count into the printed column ``witnesses``; they are not items of the family table.

**Red reading** (declared before the run). A red rule is a defect suspect until diagnosed. A
defect is fixed and the study re-runs under a fresh declaration. A red with no defect goes to
``reporting`` with an owner, and the docs state the measured rates. No threshold, count, law,
pipeline or seed moves after a verdict is seen.

**Running.** ``tests/canonical/learner_assessment_longitudinal/regenerate.py`` runs the pilot,
its smoke and, once the record is filled, the declared run and its shards, all through
:func:`tests.studies.evidence.replication.fit_properties`, which keeps a checkpoint per key, so a
stopped run resumes where it stopped.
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
from tests.studies import _learner_assessment_longitudinal_cells as cells
from tests.studies import _learner_assessment_longitudinal_laws as laws
from tests.studies import _learner_assessment_longitudinal_rules as rules
from tests.studies import _learner_assessment_longitudinal_witnesses as witnesses
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

#: The study's seed root. Every declared data set, tool draw and refit seed derives from it.
SEED = 20271331
RESAMPLING_SEED = 20271332
N = 1_000
#: The row count of every fit, as the shared driver reads it.
PRIMARY_N = N
#: Seeds below this are the probes' and the unit tests' (each of them used small integers), so
#: a stream seed that lands there is re-drawn and no stream reuses a probe seed.
PROBE_SEED_FLOOR = 100_000

PILOT = "pilot"
DECLARED = "declared"
#: The stream of a smoke, which never fits a pilot or a declared data set.
SMOKE = "smoke"
STAGES = (PILOT, DECLARED)
#: The labelled streams (plan 5.3, "Seeds").
STREAMS = ("pilot", "primary", "cells", "k3", "ipsi_truth", "direct", "smoke", "t4e", "witness")

#: The kinds of key, each one data set (or one draw) of one cell.
KINDS = (
    "history",
    "history_oracle",
    "slope",
    "density",
    "balance",
    "coverage_oracle",
    "balance_oracle",
    "ladder",
    "drift",
    "direct",
    "witness",
)
#: Each kind's property family.
FAMILIES: Mapping[str, str] = {kind: f"longitudinal_{kind}" for kind in KINDS}

#: The oracle's pipeline label.
ORACLE = "oracle"
DIRECT_DRAWS = 2_000
PRIMARY_DRAWS = 1_000
#: The ladder's pipelines (C4).
LADDER: tuple[str, ...] = ("P-ok-SL", "P-ins", "P-ok-SDR", "P-ok")
#: P-slow's second size.
SLOW_N = 4_000

#: Data sets per (kind, pipeline) of the declared run (plan 5.3). G4s's P-ok-SDR-SL entry moves
#: to 4,000 when the pilot switches G4s to it (:func:`declared_counts`).
DECLARED_COUNTS: Mapping[tuple[str, str], int] = {
    ("history", "P-ok"): 200,
    ("history", "P-gSL"): 200,
    ("history", "P-gdrop"): 200,
    ("history_oracle", ORACLE): 1_000,
    ("slope", "P-ok-SL"): 200,
    ("slope", "P-ok-SDR"): 4_000,
    ("slope", "P-ok-SDR-SL"): 200,
    ("slope", "P-overfit"): 200,
    ("slope", "P-overfit-last"): 200,
    ("density", "P-dok"): 200,
    ("density", "P-ddrop"): 200,
    ("balance", "P-rok"): 200,
    ("balance", "P-rdrop"): 200,
    ("coverage_oracle", ORACLE): 1_000,
    ("balance_oracle", ORACLE): 4_000,
    ("ladder", "P-ok-SL"): 200,
    ("ladder", "P-ins"): 200,
    ("ladder", "P-ok-SDR"): 100,
    # Printed, not gated (pilot review C, P1): a valid pipeline's ladder rate.
    ("ladder", "P-ok"): 200,
    ("drift", "P-ok"): 200,
    ("drift", "P-slow"): 200,
    # The unit witnesses at their declared seed counts (plan-C section 4), one seed per key.
    **{("witness", name): witness.count for name, witness in witnesses.WITNESSES.items()},
}
#: The direct simulations: every pipeline at ``n = 1000``, and P-slow at 4,000.
DIRECT_PIPELINES: tuple[str, ...] = tuple(laws.PIPELINES)
DIRECT: Mapping[tuple[str, int], int] = {
    **{(name, N): DIRECT_DRAWS for name in DIRECT_PIPELINES},
    ("P-slow", SLOW_N): DIRECT_DRAWS,
}

#: The pilot's data sets per (kind, pipeline) (plan 5.4).
PILOT_COUNTS: Mapping[tuple[str, str], int] = {
    ("history", "P-ok"): 40,
    ("history", "P-gSL"): 40,
    ("history", "P-gdrop"): 40,
    ("history_oracle", ORACLE): 400,
    ("slope", "P-ok-SL"): 40,
    ("slope", "P-ok-SDR"): 40,
    # 400, not 40 (impl review C1, I-m1): the switch reads the first 40, and the switched
    # G4s's pass probability reads all 400.
    ("slope", "P-ok-SDR-SL"): rules.PILOT_SDR_SL_SETS,
    ("slope", "P-overfit"): 40,
    ("slope", "P-overfit-last"): 40,
    ("density", "P-dok"): 40,
    ("density", "P-ddrop"): 40,
    ("balance", "P-rok"): 40,
    ("balance", "P-rdrop"): 40,
    ("coverage_oracle", ORACLE): 400,
    ("balance_oracle", ORACLE): 400,
    ("ladder", "P-ok-SL"): 40,
    ("ladder", "P-ins"): 40,
}
PILOT_DIRECT_DRAWS = 400
PILOT_DIRECT: Mapping[tuple[str, int], int] = {
    (name, N): PILOT_DIRECT_DRAWS for name in ("P-ok", "P-ok-SL", "P-gSL", "P-gdrop", "P-ok-IPSI")
}


@dataclass(frozen=True)
class PilotRecord:
    """The figures the pilot sets, filled from the pilot's verdicts before the declaration.

    Parameters
    ----------
    c3 : int or None
        G3a's cap (``None``: printed).
    c4 : int or None
        G4a's cap (``None``: printed).
    g4s_pipeline : str
        G4s's pipeline by the declared switch.
    g4s_pilot : tuple of int or None
        P-ok-SDR-SL's pilot count ``(x, n)`` when G4s switched to it.
    g10 : float
        G10's predictive pass probability.
    separations : mapping
        Each separation gate's pilot counts, ``(failing, total), (valid, total)``.
    """

    c3: int | None
    c4: int | None
    g4s_pipeline: str
    g4s_pilot: tuple[int, int] | None
    g10: float
    separations: Mapping[str, tuple[tuple[int, int], tuple[int, int]]]


#: The pilot's record (pilot review C), as ``pilot-verdicts.json`` in
#: ``tests/canonical/learner_assessment_longitudinal/pilot/`` gives it. The declared run refuses
#: to start without one (:func:`require_pilot_record`).
PILOT_RECORD: PilotRecord | None = PilotRecord(
    c3=20,
    c4=32,
    g4s_pipeline="P-ok-SDR",
    g4s_pilot=None,
    g10=0.997635211871672,
    separations={
        "G2": ((40, 40), (0, 40)),
        "G5": ((40, 40), (1, 40)),
        "G7": ((40, 40), (14, 40)),
        "G9": ((40, 40), (0, 40)),
    },
)
#: Where the pilot's record is committed.
PILOT_DIRECTORY = ROOT / "tests" / "canonical" / "learner_assessment_longitudinal" / "pilot"

#: Why the declared run does not start while :data:`PILOT_RECORD` is empty.
PILOT_FIRST = (
    "refused: the declared run follows the pilot (plan 5.4); run the pilot, read its verdicts "
    "and fill PILOT_RECORD first"
)


def require_pilot_record() -> PilotRecord:
    """The pilot's record, or ``SystemExit`` while it is empty."""
    if PILOT_RECORD is None:
        raise SystemExit(PILOT_FIRST)
    return PILOT_RECORD


def declared_counts(record: PilotRecord | None = PILOT_RECORD) -> dict[tuple[str, str], int]:
    """The declared run's counts, with G4s's pipeline at 4,000 by the pilot's switch."""
    counts = dict(DECLARED_COUNTS)
    if record is not None and record.g4s_pipeline == "P-ok-SDR-SL":
        counts[("slope", "P-ok-SDR-SL")] = rules.CAP_SETS
    return counts


def counts_of(stage: str) -> dict[tuple[str, str], int]:
    """Keys per (kind, pipeline) of ``stage``; a direct simulation's pipeline is ``name@n``."""
    if stage == PILOT:
        counts = dict(PILOT_COUNTS)
        direct = PILOT_DIRECT
    elif stage == DECLARED:
        counts = declared_counts(PILOT_RECORD)
        direct = DIRECT
    else:
        raise ValueError(f"unknown stage {stage!r}")
    for (pipeline, n), draws in direct.items():
        counts[("direct", f"{pipeline}@{n}")] = draws
    return counts


def cell_names(kind: str, pipeline: str) -> tuple[str, ...]:
    """The cells one key of ``(kind, pipeline)`` writes, the first its fit set."""
    extra: tuple[str, ...] = ()
    if kind == "history":
        extra = ("P-gdrop__K1", "P-gdrop__K2") if pipeline == "P-gdrop" else ()
        return (f"{pipeline}__history", f"{pipeline}__slope", *extra)
    if kind in ("history_oracle", "coverage_oracle"):
        return ("oracle__node", "oracle__family")
    if kind == "balance_oracle":
        return ("oracle__balance", "oracle__K6")
    if kind == "slope":
        return (f"{pipeline}__slope", *(("P-overfit__K3",) if pipeline == "P-overfit" else ()))
    if kind == "density":
        extra = ("P-ddrop__K4",) if pipeline == "P-ddrop" else ()
        return (f"{pipeline}__density", f"{pipeline}__balance", *extra)
    if kind == "balance":
        return (f"{pipeline}__balance", *(("P-rdrop__K5",) if pipeline == "P-rdrop" else ()))
    if kind == "ladder":
        return (f"{pipeline}__upward", f"{pipeline}__downward", f"{pipeline}__scaled")
    if kind == "drift":
        return (f"{pipeline}__delta_half",)
    if kind == "direct":
        name, n = pipeline.split("@")
        return (f"{name}__n{n}",)
    if kind == "witness":
        return (f"{pipeline.replace(' ', '_')}__seed",)
    raise ValueError(f"unknown kind {kind!r}")


def _property_cells() -> dict[str, tuple[str, ...]]:
    found: dict[str, list[str]] = {}
    for kind, pipeline in counts_of(DECLARED):
        found.setdefault(FAMILIES[kind], []).extend(cell_names(kind, pipeline))
    return {family: tuple(names) for family, names in found.items()}


#: Every property family's cells in the declared run.
PROPERTY_CELLS: Mapping[str, tuple[str, ...]] = _property_cells()

#: The primary phase: P-ok's ``always`` against ``never`` on LC, a sanity row no verdict reads.
PRIMARY_SCENARIO = "LC"
SCENARIOS = {PRIMARY_SCENARIO: ("always_vs_never",)}
PRIMARY_REPLICATES = PRIMARY_DRAWS

STUDY = StudyRecord(
    name="learner-assessment readings on longitudinal fits",
    slug="learner-assessment-longitudinal",
    artifacts=ROOT / "tests" / "canonical" / "learner_assessment_longitudinal",
    document="docs/technical-reference/method-evidence/learner-assessment-longitudinal.md",
    anchor="learner-assessment-readings-on-longitudinal-fits",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-learner-assessment-longitudinal",
    reference=None,
    failure_bound={"cleverly-learner-assessment-longitudinal": 0.01},
    modules=(
        "tests/studies/learner_assessment_longitudinal.py",
        "tests/studies/learner_assessment_longitudinal_properties.py",
        "tests/studies/_learner_assessment_longitudinal_cells.py",
        "tests/studies/_learner_assessment_longitudinal_laws.py",
        "tests/studies/_learner_assessment_longitudinal_rules.py",
        "tests/studies/_learner_assessment_longitudinal_witnesses.py",
        "tests/studies/_learner_assessment_rules.py",
        "tests/studies/_learner_assessment_cells.py",
        "tests/studies/_learner_assessment_dose_laws.py",
        "tests/studies/_learner_assessment_dose_rules.py",
        "tests/studies/_learner_assessment_laws.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.learner_assessment_longitudinal",
    properties_module="tests.studies.learner_assessment_longitudinal_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=("printed.csv",),
    publication_policy="reporting",
)

CONFIGURATION = {
    "lc_nodes": laws.LC_NODES,
    "lm_nodes": laws.LM_NODES,
    "lm_shift": laws.LM_SHIFT,
    "ipsi_delta": laws.IPSI_DELTA,
    "ladder": list(cells.LADDER),
    "ladder_refits": cells.LADDER_REFITS,
    "se_scale": cells.SE_SCALE,
    "counts": {f"{kind}/{pipeline}": count for (kind, pipeline), count in DECLARED_COUNTS.items()},
    "direct": {f"{name}/n{n}": draws for (name, n), draws in DIRECT.items()},
}


# ---- seeds -------------------------------------------------------------------------------------


def seed_of(stream: str, *labels: str | int) -> int:
    """The seed of ``labels`` on ``stream``: a hash under :data:`SEED`, off the probes' range."""
    if stream not in STREAMS:
        raise ValueError(f"unknown stream {stream!r}")
    attempt = 0
    while True:
        parts = (stream, *labels, *(("retry", attempt) * bool(attempt)))
        digest = hashlib.blake2b("\x1f".join(map(str, parts)).encode(), digest_size=8).digest()
        sequence = np.random.SeedSequence(entropy=SEED, spawn_key=(int.from_bytes(digest, "big"),))
        seed = int(sequence.generate_state(1)[0] % (2**31 - 1))
        if seed >= PROBE_SEED_FLOOR:
            return seed
        attempt += 1


def _stream(stage: str, kind: str) -> str:
    if stage in (PILOT, SMOKE):
        return stage
    if stage != DECLARED:
        raise ValueError(f"unknown stage {stage!r}")
    if kind in ("k3", "direct", "witness"):
        return kind
    return "cells"


def data_seed(stage: str, kind: str, pipeline: str, index: int) -> int:
    """The data set's seed. A pipeline's data sets are shared across its cells, so C2 reads
    P-ok-SL on the ladder's data sets (plan 5.3, C2)."""
    group = kind if kind in ("k3", "direct", "witness") or pipeline == ORACLE else "cells"
    return seed_of(_stream(stage, kind), "data", group, pipeline, index)


def tool_seed(stage: str, kind: str, pipeline: str, index: int) -> int:
    """The tool's own ``random_state`` on that data set."""
    return seed_of(_stream(stage, kind), "tool", kind, pipeline, index)


def draw_seed(stage: str, pipeline: str, index: int) -> int:
    """The seed of draw ``index`` of a direct simulation (``pipeline`` is ``name@n``)."""
    return seed_of(_stream(stage, "direct"), "draw", pipeline, index)


# ---- one key -----------------------------------------------------------------------------------


def sample(stage: str, kind: str, pipeline: str, index: int) -> dict[str, Any]:
    """The readings of one key: one data set of one cell, or one draw of a direct simulation.

    A P-overfit slope key also fits K3's companion on stream ``k3`` (key ``"k3"``).
    """
    seed = data_seed(stage, kind, pipeline, index)
    tool = tool_seed(stage, kind, pipeline, index)
    if kind == "history":
        return cells.history_sample(pipeline, N, seed, tool_seed=tool)
    if kind == "history_oracle":
        return cells.history_oracle(N, seed, tool_seed=tool)
    if kind == "slope":
        found = cells.slope_sample(pipeline, N, seed, tool_seed=tool)
        if pipeline == "P-overfit":
            found["k3"] = cells.recalibration_sample(N, data_seed(stage, "k3", pipeline, index))
        return found
    if kind == "density":
        return cells.density_sample(pipeline, N, seed, tool_seed=tool)
    if kind == "balance":
        return cells.balance_sample(pipeline, N, seed, tool_seed=tool)
    if kind == "coverage_oracle":
        return cells.coverage_oracle(N, seed, tool_seed=tool)
    if kind == "balance_oracle":
        return cells.balance_oracle(N, seed)
    if kind == "ladder":
        return cells.ladder_sample(pipeline, N, seed, tool_seed=tool)
    if kind == "drift":
        return cells.drift_sample(pipeline, N, seed, tool_seed=tool)
    if kind == "witness":
        return dict(witnesses.WITNESSES[pipeline].sample(seed))
    if kind == "direct":
        name, n = pipeline.split("@")
        return cells.direct_sample(name, int(n), draw_seed(stage, pipeline, index))
    raise ValueError(f"unknown kind {kind!r}")


# ---- budget ------------------------------------------------------------------------------------

#: Declared seconds per fit at ``n = 1000`` (plan 5.5, the probe rates scaled to ``T = 3``).
FIT_SECONDS: Mapping[str, float] = {
    "P-ok": 0.7,
    "P-ok-SDR": 0.7,
    "P-ok-SDR-SL": 2.3,
    "P-ok-IPSI": 0.7,
    "P-ok-SL": 3.6,
    "P-gSL": 4.5,
    "P-gdrop": 0.7,
    "P-gdrop-IPSI": 0.7,
    "P-overfit": 1.0,
    "P-overfit-last": 1.0,
    "P-ins": 0.4,
    "P-slow": 1.0,
    "P-dok": 1.5,
    "P-ddrop": 1.5,
    "P-rok": 1.5,
    "P-rdrop": 1.5,
}
#: Fits per key beyond the base fit, and tool seconds per key beyond its fits.
EXTRA_FITS: Mapping[str, int] = {"ladder": cells.LADDER_REFITS, "drift": 80}
TOOL_SECONDS: Mapping[str, float] = {
    "history": 1.5,
    "history_oracle": 0.2,
    "slope": 0.1,
    "k3": 0.1,
    "density": 1.0,
    "balance": 0.1,
    "coverage_oracle": 0.3,
    "balance_oracle": 0.02,
    "ladder": 0.5,
    "drift": 0.5,
    "direct": 0.0,
}


def key_seconds(kind: str, pipeline: str, rates: Mapping[str, float] | None = None) -> float:
    """The CPU seconds of one key at the declared (or the given) seconds per fit."""
    rate = dict(FIT_SECONDS if rates is None else {**FIT_SECONDS, **rates})
    if kind in ("history_oracle", "coverage_oracle", "balance_oracle"):
        return TOOL_SECONDS[kind]
    if kind == "witness":
        return witnesses.WITNESSES[pipeline].seconds
    if kind == "direct":
        name, n = pipeline.split("@")
        return rate[name] * int(n) / N
    seconds = rate[pipeline] * (1 + EXTRA_FITS.get(kind, 0)) + TOOL_SECONDS[kind]
    if kind == "slope" and pipeline == "P-overfit":
        seconds += rate["P-overfit"] + TOOL_SECONDS["k3"]
    return seconds


def budget(
    stage: str = DECLARED,
    rates: Mapping[str, float] | None = None,
    measured: Mapping[tuple[str, str], float] | None = None,
) -> dict[str, float]:
    """CPU-hours per kind and in total: the declared seconds per fit, the given ``rates``, or
    the ``measured`` seconds per key of a (kind, pipeline) where a smoke timed it."""
    hours: dict[str, float] = {}
    for (kind, pipeline), count in counts_of(stage).items():
        seconds = (measured or {}).get((kind, pipeline))
        if seconds is None:
            seconds = key_seconds(kind, pipeline, rates)
        hours[kind] = hours.get(kind, 0.0) + count * seconds / 3600.0
    hours["total"] = sum(hours.values())
    return hours


# ---- the primary phase -------------------------------------------------------------------------


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one primary sample from an explicit seed for the published-seed audit."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    truth = laws.lc_static_truth(1) - laws.lc_static_truth(0)
    return laws.draw(scenario, n, seed), {"always_vs_never": truth}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one replication from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """P-ok's ``always`` against ``never`` as one primary row."""
    result = cells._fit("P-ok", len(frame), seed, frame=frame)
    estimate = result.contrast(
        lambda v: float(v[0] - v[1]), ["ey_regimen[always]", "ey_regimen[never]"]
    )
    low, high = (float(value) for value in estimate.ci)
    reference = float(truth_map["always_vs_never"])
    return [
        {
            "implementation": STUDY.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": len(frame),
            "estimand": "always_vs_never",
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
    "SMOKE",
    "STUDY",
    "PilotRecord",
    "budget",
    "cell_names",
    "counts_of",
    "data_seed",
    "declared_counts",
    "draw_and_fit",
    "draw_from_seed",
    "draw_scenario",
    "key_seconds",
    "require_pilot_record",
    "sample",
    "seed_of",
    "tool_seed",
]
