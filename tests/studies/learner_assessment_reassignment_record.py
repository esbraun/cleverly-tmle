"""The registration record of the reassignment study (``learner-assessment-reassignment``).

The declared run of :mod:`tests.studies.learner_assessment_reassignment` ran at commit
``59462249`` in three shards, and its ``combine`` step wrote the rows, the combined manifest and
``verdicts.json`` that ``tests/canonical/learner_assessment_reassignment/run`` commits. That
module is hashed into the run's manifest, so this one holds what registration adds without
editing it:

- the committed run: its rows, its verdicts recomputed by the study's own ``summarize``, and
  the calibration cells the ``reassignment`` rows of the verdict registry cite
  (:func:`cells`), with the binomial event count each cited cell's samples redraw to;
- the framework record :data:`STUDY` and its **primary phase**: the shipped pipeline each family's
  claim centres on, P-ok2 on L1 at ``n = 1000`` and P-ok3 on L2 at ``n = 4000``, fitted on 1,000
  draws of each from :data:`STUDY`'s own seed stream, against the laws' exact ATEs. It is a
  sanity row no verdict reads, as the X130 Part A and Part B studies have.

The property phase refits nothing. :mod:`tests.studies.learner_assessment_reassignment_properties`
maps the committed run rows onto the framework's property rows, so the framework's
``properties.csv`` is a function of the committed run alone.

**Expected primary readings** (declared before the primary runs). Each scenario gets one
``summary.csv`` and one ``performance-tests.csv`` row under the default :class:`Margins`, at 99%
confidence: the bias interval within 0.25 empirical SD, the Clopper-Pearson lower bound of the
coverage at least 0.90, and the SE-ratio interval inside [0.80, 1.20]. The study's own
measurements of the two pipelines on the real laws predict:

- **L1, P-ok2, n = 1000:** bias about +0.12 SD, SE ratio about 0.97, coverage about 0.94. The
  sources are the pilot's direct simulation (``RECORDED_ENTRIES``: bias 0.116, SE-ratio interval
  0.941 to 1.002) and the run's ``L1-1000-P-ok2`` readings (bias 0.069 SD, SE ratio 0.995). The
  row is expected to hold every margin, with probability about 0.93.
- **L2, P-ok3, n = 4000:** bias about +0.05 SD, SE ratio about 0.91, coverage about 0.926. The
  sources are the pilot's direct simulation (``RECORDED_ENTRIES``: bias 0.053, SE-ratio interval
  0.885 to 0.942) and the run's ``L2-4000-P-ok3`` readings (SE ratio 0.913, coverage 0.920). The
  bias and SE-ratio rows are expected to hold. The coverage floor holds with probability about
  0.30, 0.53 and 0.75 at a true coverage of 0.920, 0.925 and 0.930, so the coverage row is red
  with probability about 0.4 to 0.6.

**Red reading** (declared before the primary runs). The primary rows gate nothing, and no primary
reading moves a verdict of the reassignment run, whose size gate for P-ok3 (B2) held at 0 of 80.

- **A red L2 coverage row is diagnosed now.** It is the measured finite-sample standard-error
  shortfall of the fixed-capacity booster propensity (100 rounds, depth 2) at ``n = 4000``, which
  the pilot and the run each measured. It is not a defect. The study publishes it under
  ``reporting`` at its registered budget and margin, with the owner row
  ``X130-reassignment-booster-se`` in the roadmap's red-cell owners, added with the red row.
- **Every other red row is a defect suspect.** A red L1 row, or a red L2 bias or SE-ratio row, is
  not expected. It is diagnosed under the red-cell rule before the study registers.
- **P-ok3 stays the L2 pipeline.** P-ok4 would pass the coverage floor more often, but the binary
  family's size claim rests on P-ok3, so switching would make the row easier, not more meaningful.

No count, law, pipeline, margin or seed moves after a verdict is seen.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learner_assessment_laws as laws
from tests.studies import learner_assessment_reassignment as study
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

STUDY_ID = "learner-assessment-reassignment"
ARTIFACTS = ROOT / "tests" / "canonical" / "learner_assessment_reassignment"
#: The committed run: the combined rows, ``manifest.json`` and ``verdicts.json``.
RUN = ARTIFACTS / "run"
#: The commit the run's three shards ran at, and the branches that hold their checkpoints.
RUN_COMMIT = "59462249239a7317f53fa21ef53dd88b39996457"
RUN_BRANCHES = tuple(f"claude/project-thread-vt4nh2-a3-run-{shard}" for shard in range(3))
#: The SHA-256 over the committed row files, in name order, each name followed by its bytes.
#: The property phase refuses rows that do not hash to it, so the framework manifest, which
#: hashes this module, binds the rows its property files were built from.
RUN_ROWS_SHA256 = "24afacd44e32c1f478a28344ed5a2b4e56bea7cf07d519a9b7b486a38920b71d"

#: The binomial rows' event-count bound: for each cell kind the smallest event or non-event count
#: in either arm over its cited cells' samples, and the larger of the two, so that both the size
#: and the power cells reach down to it (``check_scope_containment``). The size cells reach 520
#: and the power cell 565.
BINOMIAL_MIN_EVENTS = 565


# ---- the committed run -------------------------------------------------------------------------


def row_files(run: Path | None = None) -> list[Path]:
    """The run's rows in case-sensitive name order, even on Windows."""
    directory = RUN if run is None else run
    return sorted(directory.glob("*.jsonl"), key=lambda path: path.name)


def rows_sha256(files: Sequence[Path] | None = None) -> str:
    """The digest :data:`RUN_ROWS_SHA256` records."""
    digest = hashlib.sha256()
    for path in row_files() if files is None else files:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def committed_verdicts() -> dict[str, Any]:
    """The run's ``verdicts.json``."""
    return dict(json.loads((RUN / "verdicts.json").read_text(encoding="utf-8")))


def recomputed_verdicts(out: Path = RUN) -> dict[str, Any]:
    """``verdicts.json`` recomputed by the study's own ``summarize`` from the rows under ``out``.

    The JSON round trip turns tuples into lists, as the committed file holds them.
    """
    return dict(json.loads(json.dumps(study.summarize(out))))


def min_event_count(arm_name: str, index: int) -> int | None:
    """The smallest event or non-event count in either arm of sample ``index`` of a binary arm."""
    arm = study.ARMS_BY_NAME[arm_name]
    if arm.law != "L2":
        return None
    frame = laws.draw_law(arm.law, arm.n, study.sample_seed(arm.block, index), slope=study.SLOPE)
    counts: list[int] = []
    for treated in (0, 1):
        outcome = frame.loc[frame["A"] == treated, "Y"].to_numpy()
        events = int(np.count_nonzero(outcome > 0.5))
        counts.extend((events, outcome.size - events))
    return min(counts)


def arm_min_event_count(arm_name: str) -> int | None:
    """The smallest :func:`min_event_count` over an arm's declared samples."""
    arm = study.ARMS_BY_NAME[arm_name]
    if arm.law != "L2":
        return None
    return min(int(min_event_count(arm_name, index) or 0) for index in range(arm.count))


#: Each cited arm's kind, and the rules whose verdicts decide whether it passed.
CELL_RULES: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "L1-1000-P-ok2": ("size", ("G2 L1-1000",)),
    "L1-1000-P-qg": ("size", ("G3 L1-1000",)),
    "L1-4000-P-ok2": ("size", ("G2 L1-4000",)),
    "L1-4000-P-ok4": ("size", ("G2 L1-4000 P-ok4",)),
    "L1-4000-P-qg": ("size", ("G3 L1-4000",)),
    "L1-1000-P-mis": ("power", ("G1 L1-1000", "G4 L1-1000")),
    "L1-4000-P-mis": ("power", ("G1 L1-4000", "G4 L1-4000")),
    "L2-4000-P-ok3": ("size", ("B2 L2-4000 P-ok3",)),
    "L2-4000-P-ok4": ("size", ("B2 L2-4000 P-ok4",)),
    "L2-4000-P-qg": ("size", ("B3 L2-4000",)),
    "L2-4000-P-mis": ("power", ("B1 L2-4000", "B4 L2-4000")),
    study.SE_RATIO_POWER_CELL: ("power", ("S6",)),
}


def cells(
    verdicts: Mapping[str, Any] | None = None,
    event_counts: Mapping[str, int | None] | None = None,
) -> dict[str, Any]:
    """Each cited arm's calibration cell: its kind, whether its rules held, its configuration.

    ``verdicts`` defaults to the committed ``verdicts.json``; a cell passes when every rule in
    :data:`CELL_RULES` for it holds as declared. ``event_counts`` maps a binary arm to its
    smallest event count; by default every binary cell records :data:`BINOMIAL_MIN_EVENTS`'s
    arm-level counts, which ``tests/unit/test_learner_assessment_reassignment_run.py`` redraws.
    """
    from cleverly.validation._interpretation import CalibrationCell

    shown = committed_verdicts()["rules"] if verdicts is None else verdicts
    counts = dict(RECORDED_EVENT_COUNTS if event_counts is None else event_counts)
    out = {}
    for arm, (kind, names) in CELL_RULES.items():
        passed = all(shown[name]["passed"] is True for name in names)
        out[arm] = CalibrationCell(
            kind=kind,  # type: ignore[arg-type]
            passed=passed,
            configuration=study.cell_configuration(arm, counts.get(arm)),
        )
    return out


#: Each cited binary arm's smallest event count over its samples, redrawn by the unit test.
RECORDED_EVENT_COUNTS: Mapping[str, int | None] = {
    "L2-4000-P-ok3": 551,
    "L2-4000-P-ok4": 520,
    "L2-4000-P-qg": 544,
    "L2-4000-P-mis": 565,
}


# ---- the framework record and its primary phase ------------------------------------------------

#: The primary phase: the pipeline each family's claim centres on, at the size its rows reach.
PRIMARY_PIPELINES: Mapping[str, str] = {"L1": "P-ok2", "L2": "P-ok3"}
SCENARIOS: Mapping[str, tuple[str, ...]] = {"L1": ("ate",), "L2": ("ate",)}
PRIMARY_N = 1_000
SCENARIO_N: Mapping[str, int] = {"L2": 4_000}
PRIMARY_REPLICATES = 1_000
#: The first root after the reassignment study's own (20271306) whose primary seeds avoid every
#: integer range an earlier X130 run drew from (``PRIOR_SEED_RANGES``); 20271307 did not.
SEED = 20271308
RESAMPLING_SEED = 20271309
#: The primary smoke's stream, disjoint from the declared primary's.
SMOKE_PRIMARY = "smoke_primary"

#: The property families: one cell per rule (its per-sample count), the per-sample readings of
#: every arm, and the entry simulations whose statuses the false-alarm rules read.
RULE_FAMILY = "reassignment_rules"
READING_FAMILY = "reassignment_readings"
ENTRY_FAMILY = "reassignment_entries"

#: A rule cell's suffix by rule kind.
RULE_SUFFIX: Mapping[str, str] = {
    "false_alarm": "false_alarm",
    "detect": "detect",
    "keep": "keep",
    "c1": "c1",
    "c2": "plain_fail",
    "se_ratio": "below",
}
#: The shipped readings every arm records, and the plain ones the c2 arms record.
SHIPPED_READINGS = study.READINGS
PLAIN_READINGS = ("bias", "coverage")


def rule_cell(rule: Any) -> str:
    """The property cell a rule's verdict is written on."""
    return f"{rule.arms[0]}__{RULE_SUFFIX[rule.kind]}"


def plain_arms() -> tuple[str, ...]:
    """The arms whose plain readings a c2 rule reads."""
    return tuple(rule.arms[0] for rule in study.RULES if rule.kind == "c2")


def reading_cells(arm_name: str) -> tuple[str, ...]:
    """An arm's reading cells: each shipped reading, its failed refits, and plain readings."""
    plain = PLAIN_READINGS if arm_name in plain_arms() else ()
    return (
        *(f"{arm_name}__{name}" for name in SHIPPED_READINGS),
        f"{arm_name}__failed_refits",
        *(f"{arm_name}__plain_{name}" for name in plain),
    )


def entry_cell(entry: Any) -> str:
    """An entry simulation's property cell."""
    return f"{entry.law}-{entry.n}-{entry.pipeline}__direct"


PROPERTY_CELLS: Mapping[str, tuple[str, ...]] = {
    RULE_FAMILY: tuple(rule_cell(rule) for rule in study.RULES),
    READING_FAMILY: tuple(cell for arm in study.ARMS for cell in reading_cells(arm.name)),
    ENTRY_FAMILY: tuple(entry_cell(entry) for entry in study.ENTRIES),
}


STUDY = StudyRecord(
    name="reassignment plasmode readings",
    slug=STUDY_ID,
    artifacts=ARTIFACTS,
    document="docs/technical-reference/method-evidence/learner-assessment-reassignment.md",
    anchor="reassignment-plasmode-readings",
    scenarios=SCENARIOS,
    scenario_n=SCENARIO_N,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-learner-assessment-reassignment",
    reference=None,
    failure_bound={"cleverly-learner-assessment-reassignment": 0.01},
    modules=(
        "tests/studies/learner_assessment_reassignment_record.py",
        "tests/studies/learner_assessment_reassignment_properties.py",
        *study.STUDY_MODULES,
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.learner_assessment_reassignment_record",
    properties_module="tests.studies.learner_assessment_reassignment_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
)

CONFIGURATION = {
    "primary_pipelines": dict(PRIMARY_PIPELINES),
    "l2_slope": study.SLOPE,
    "folds": laws.N_FOLDS,
    "q_bounds": list(laws.Q_BOUNDS),
    "run_commit": RUN_COMMIT,
    "run_rows_sha256": RUN_ROWS_SHA256,
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one primary sample from an explicit seed for the published-seed audit."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    frame = laws.draw_law(scenario, n, seed, slope=study.SLOPE)
    return frame, {"ate": float(laws.truth(scenario, slope=study.SLOPE))}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one replication from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """The scenario's centre pipeline's ATE as one primary row."""
    result = study.fit(scenario, PRIMARY_PIPELINES[scenario], frame, seed)
    estimate = result["ate"]
    low, high = (float(value) for value in estimate.ci)
    reference = float(truth_map["ate"])
    return [
        {
            "implementation": STUDY.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": result.n,
            "estimand": "ate",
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
    """Draw and fit every declared primary replication."""
    sizes = STUDY.sizes(n)
    outcomes = replication.fit_primary(
        [
            (scenario, index, sizes[scenario])
            for scenario in STUDY.scenarios
            for index in range(replicates)
        ],
        _replicate,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


def smoke_primary(replicates: int) -> pd.DataFrame:
    """The primary rows of ``replicates`` draws per scenario on the :data:`SMOKE_PRIMARY` stream."""
    rows = []
    for scenario in SCENARIOS:
        for replicate in range(replicates):
            seed = stream_seed(STUDY, SMOKE_PRIMARY, scenario, replicate)
            frame, truths = draw_from_seed(scenario, STUDY.n_of(scenario), seed)
            rows += cleverly_rows(frame, truths, scenario, replicate, seed)
    return pd.DataFrame(rows).loc[:, list(REPLICATE_COLUMNS)]


def primary_seeds(stream: str | None = None, replicates: int = PRIMARY_REPLICATES) -> list[int]:
    """Every declared primary seed, or a named stream's (the smoke's)."""
    return [
        replicate_seed(STUDY, scenario, index)
        if stream is None
        else stream_seed(STUDY, stream, scenario, index)
        for scenario in SCENARIOS
        for index in range(replicates)
    ]


def run_seeds() -> set[int]:
    """Every seed the declared run drew: each arm's sample and fit seeds and each entry draw's."""
    seeds: set[int] = set()
    for arm in study.ARMS:
        for index in range(arm.count):
            seeds.add(study.sample_seed(arm.block, index))
            seeds.add(study.fit_seed(arm.block, index))
    for entry in study.ENTRIES:
        seeds.update(study.entry_seed(entry, draw) for draw in range(study.ENTRY_DRAWS))
    return seeds


__all__ = [
    "ARTIFACTS",
    "BINOMIAL_MIN_EVENTS",
    "CELL_RULES",
    "CONFIGURATION",
    "PRIMARY_PIPELINES",
    "RUN",
    "RUN_COMMIT",
    "STUDY",
    "STUDY_ID",
    "cells",
    "cleverly_rows",
    "committed_verdicts",
    "draw_and_fit",
    "draw_from_seed",
    "min_event_count",
    "recomputed_verdicts",
    "rows_sha256",
    "smoke_primary",
]
