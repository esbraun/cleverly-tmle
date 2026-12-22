r"""Evidence for the censored PIT of continuous-time survival fits (``survival-calibration-continuous``).

The subject is not an estimator but a test that :func:`cleverly.survival.censored_pit` prints
about a fit's own nuisance curves: the censored probability integral transform of the all-cause
survival curve and of the censoring curve, each binned into :data:`BINS` bins, merged from the
lowest bin up until a group holds :data:`MERGE_EVENTS` observed occurrences, and compared with
the bins' widths by a Wald statistic centred at the null (:mod:`cleverly.survival._pit`). The
study validates the test, not any learner (X131 plan rev 7, section 5, plans repository): the
correct arms fit correctly specified main-terms Cox hazards as known-correct nuisances, the
wrong arms deliberately wrong ones.

**Laws** (:mod:`tests.studies._survival_calibration_laws`). ``C`` is a Weibull-type law with
linear log hazards for the event and the censoring; ``Cc`` adds a competing cause; ``Ch`` raises
the censoring for an event share of about 0.20. ``NPH`` makes the event coefficient of ``L1``
switch sign at the window median of the events, ``CW`` the censoring coefficient of ``L2`` at
the window median of the censorings (:mod:`tests.studies._survival_calibration_laws`), and ``INT`` adds an omitted ``L1 L2`` interaction to the event; each
has a competing-cause twin. The switch sizes are set by the design test's noncentrality search
(:data:`SWITCH_ARTIFACT`).

**The fit.** ``ContinuousSurvivalTMLE(horizons=(t80,), cross_fit=True, n_folds=10)`` with
``CoxHazard("main")`` as the only hazard and censoring learner and a main-terms logistic
treatment model, at ``n = 2000``; ``t80`` is the law's 80th percentile of the observed time
(:data:`TARGET_TIME`). Each fit is read by both runs of the test on the record's out-of-fold
curves, through the array entry point :func:`~cleverly.survival._pit.pit_reading` that the
public reading calls.

**Oracle cells** (no fit). Each draw is read through the same
:func:`~cleverly.survival._pit.pit_reading` with the true ``S`` and ``G`` at each row's time,
cut at the draw's own last observed time at or before ``t80``, so they measure the Wald and
merge machinery's own size, which a conservative efficient fit could mask.

=======  =========  ===========================================  =====  ==========================
cell     law        readings                                     R      gate
=======  =========  ===========================================  =====  ==========================
F1       C          size, survival and censoring; either         3000   Wilson upper <= 0.075
F2       Cc         size, both; either                           3000   same
F3       Ch         size, both; either                           3000   same, or a reading
O1-O3    C, Cc, Ch  oracle size, both; either                    3000   as F1 (O3 as F3)
D1       NPH        power survival; size censoring               1000   Wilson lower >= 0.75
D2       INT        rejection survival; size censoring           1000   reading
D3       CW         power censoring; size survival               1000   as D1
D4, D6   NPHc, CWc  as D1, D3                                    1000   as D1, D3
D5       INTc       as D2                                        1000   reading
M1       C          spreading dropped (mutation), both runs      500    Wilson lower >= 0.90
=======  =========  ===========================================  =====  ==========================

"either" is the share of fits in which either run rejects, a reading. The size readings of the
D cells are declared readings: a Wilson lower limit above 0.075 there is a defect suspect,
routed like a red cell. A withheld test (too few events, or a degenerate covariance) counts as
a rejection in a size reading and as a non-rejection in a power or mutation reading, the
unfavourable side of each gate; the per-fit record keeps the reason.

**Declared state** (plan rev 7, section 5, "P0 oracle outcome and stop-rule override", and Q4
to Q6). P0's oracle part fired the plan's stop rule on ``C`` (above 0.055 at every ``m``); the
diagnosis found no defect, and the rule is overridden on pooled evidence: three independent
chi-square draw sets of 20,000 on ``C`` at ``m = 10`` read .0543 (survival) and .0538
(censoring) together (:data:`POOLED_ORACLE`), and the restated rule (pooled point estimate and
Wilson lower limit both at most 0.055) holds. So ``m = 10`` (:data:`MERGE_EVENTS`, the shipped
constant), the Wald reads the chi-square reference, F3 and O3 are gated (:data:`HEAVY_ROLE`,
``Ch`` at ``m = 10`` reads .0542/.0524), and D2 and D5 stay ungated readings of the global
test's blind spot. :data:`DECLARATION_PENDING` is empty, so the declared run may start.

**The primary phase** is a sanity row, not a reading of the test: :data:`PRIMARY_REPLICATES`
fits of law ``C`` with the study's estimator, each reporting the risk difference at ``t80``
against its exact value (:func:`primary_truth`), on the record's own primary seeds. It shows the
fit whose curves the test reads is the correctly specified fit it is declared to be; no verdict
of the censored PIT reads it, and as a row of a gated record it gates the run like any
primary.

**Seeds.** Each cell has its own named stream (:data:`STREAMS`); the pilot P0
(:mod:`tests.studies.survival_calibration_continuous_pilot`) and smokes draw from their own
(:data:`PILOT_STREAM`, :data:`SMOKE_STREAM`). A key's sample seed is a 64-bit value
(:func:`sample_seed`), so the sample seeds of every declared and pilot key are distinct, which
the design test checks; the fit's ``random_state`` is a separate 32-bit value
(:func:`fit_seed`).

**Per-fit record** (:data:`RECORD_COLUMNS`). Both runs' p-values, statistics and degrees of
freedom, the number of merged groups, the lowest group's observed occurrences, each run's
observed share (its occurrences at or before the grid's end over ``n``; the survival run's is
the event share), whether either run rejects, the grid's end and the fit's seconds.

**Red-cell reading** (declared before the run). A size row above its gate: the test is
mis-sized on that law; the rule stays descriptive for that configuration, the docs print the
measured rate, and the thread diagnoses the merge rule and covariance before any rerun, under a
new declaration. A power row below its gate narrows the rule's scope as plan section 5 states.
M1 below its gate is a blocker: the control cannot see the failure it targets. A red primary
is a fit defect suspect: the censored PIT gates are still read, but nothing is registered until
the thread diagnoses the fit. No threshold,
count, law, switch size or seed moves after a verdict is seen.

**Rerun declaration** (2026-12-03, X131 underflow-fix plan, section 8). The first declared run
(at ``703e410d``, recorded at ``412be1d2d`` on ``claude/x131-declared``) lost 36 of D4's 1,000
fits to the engine's survival-underflow refusal, over the failure bound of 0.01. That refusal
was a library defect, fixed in esbraun/cleverly-tmle#986, so the run is void and reruns in full
at the fixed commit. Nothing in the design moves: cells, laws, switch sizes, seeds, streams,
counts and gates are those above; the property module's ``PROPERTY_RULES``, added after the
void run (``412be1d2d``), restate these Wilson gates and read nothing else. The fix changes no fit
that the old engine completed, so every key other than D4's 36 lost fits must reproduce the void
run's per-fit record exactly: the ``record_*`` columns of ``property-replicates.parquet`` but
``record_seconds``, joined on cell and ``record_replicate``, and the primary's
``replicates.parquet``, a NaN equal to a NaN. Every gate row other than D4's must equal the void
run's. D4's ``failed_replicates``, ``properties.csv``, the failure files and the manifest are
expected to move. A difference elsewhere is a defect suspect in the fix, diagnosed before
anything registers. This is the only rerun: what D4 reads at this commit stands, even if it
exceeds the failure bound again.

**Second rerun declaration** (2026-12-07, Fix-21). The engine fitted every nuisance hazard on all
follow-up, past the last target time; Fix-21 fits them on the window up to it (the censoring
fit strictly short of it) and adds ``last`` to the censored PIT. That is a library defect fix,
not a response to any verdict: every registered verdict above passed. The window leaves the old
switch knots (the medians of ``C``'s event and censoring times, 1.005 and 1.156) at or past the
switch laws' target times, where the fits no longer see them, so D1, D3, D4 and D6 would measure
a switch the fit cannot detect. The design therefore moves, once, before any run at the fixed
commit: each knot now halves its proportional base law's occurrences before ``t80``
(:mod:`tests.studies._survival_calibration_laws`), the noncentrality search reruns on windowed
limit fits (NPH 0.7, NPHc 1.1, CW 1.1, CWc 1.2), and P0's ``switch`` part confirms each size on
400 windowed fits under the pilot's switch rule (a law below 0.85 steps up by 0.1), all before
the declared run: NPH read 0.77 and NPHc 0.81 there, so they stepped to 0.8 and 1.2, where both
read 0.94 (CW 0.87, CWc 0.87). The switch
laws' target times and shares follow from the new laws. Cells, counts, gates, seeds and streams do not move. The oracle cells O1 to O3 read no fit and their
laws did not change, so their per-key records must reproduce the registered run's exactly (a
difference is a defect suspect, diagnosed before anything registers); F1 to F3, D1 to D6, M1 and
the primary read windowed fits and are expected to move. The run is declared in full at the
fixed commit and what it reads stands.
"""

from __future__ import annotations

import hashlib
import math
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd
from scipy import stats

from cleverly.survival import ContinuousSurvivalTMLE, _pit
from cleverly.survival import diagnostics as survival_diagnostics
from cleverly.survival.cox import CoxHazard
from cleverly.survival.result import contrast_name
from tests.parallel import STUDY_JOBS
from tests.studies import _survival_calibration_laws as laws
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

N: Final[int] = 2_000
#: The row count of every fit, as the shared driver reads it.
PRIMARY_N: Final[int] = N
N_FOLDS: Final[int] = 10
#: The bins of every reading: the public reading's default, the one count it licenses.
BINS: Final[int] = _pit.DEFAULT_BINS
#: The merge threshold the declared run reads: the shipped constant, which P0 fixes.
MERGE_EVENTS: Final[int] = _pit.MERGE_EVENTS
#: The level of every reading.
LEVEL: Final[float] = 0.05
SEED: Final[int] = 2026120231
RESAMPLING_SEED: Final[int] = 2026120232

#: The design test's noncentrality search, committed (plan section 5).
SWITCH_ARTIFACT: Final[Path] = Path(__file__).with_name(
    "survival_calibration_continuous_switch.json"
)

#: The target time of each law: its 80th percentile of the observed time, from the law
#: (:func:`tests.studies._survival_calibration_laws.t80`), fixed here for the declaration and
#: recomputed by the design test.
TARGET_TIME: Final[Mapping[str, float]] = {
    "C": 1.295446,
    "Cc": 1.011657,
    "Ch": 0.761002,
    "C10": 0.475484,
    "NPH": 1.146181,
    "INT": 1.294495,
    "CW": 1.081536,
    "NPHc": 0.886313,
    "INTc": 1.016770,
    "CWc": 0.875467,
}

#: Each law's event share, the events of any cause at or before ``t80`` over ``n``, and its
#: censored share before ``t80`` (the rest, 0.20, is followed past ``t80``), from the law
#: (:func:`tests.studies._survival_calibration_laws.shares`). The expected event count of a
#: fit is the event share times :data:`N`.
EVENT_SHARE: Final[Mapping[str, float]] = {
    "C": 0.4428,
    "Cc": 0.5323,
    "Ch": 0.2043,
    "C10": 0.1019,
    "NPH": 0.4933,
    "INT": 0.4512,
    "CW": 0.3559,
    "NPHc": 0.5869,
    "INTc": 0.5431,
    "CWc": 0.4349,
}
CENSORED_SHARE: Final[Mapping[str, float]] = {
    "C": 0.3572,
    "Cc": 0.2677,
    "Ch": 0.5957,
    "C10": 0.6981,
    "NPH": 0.3067,
    "INT": 0.3488,
    "CW": 0.4441,
    "NPHc": 0.2131,
    "INTc": 0.2569,
    "CWc": 0.3651,
}


def expected_events(law: str) -> float:
    """The expected events of any cause at or before ``t80`` in one fit of ``law``."""
    return EVENT_SHARE[law] * N


# ---- cells -------------------------------------------------------------------------------------

SIZE: Final = "size"
POWER: Final = "power"
READING: Final = "reading"
RUNS: Final[tuple[_pit.Curve, _pit.Curve]] = ("survival", "censoring")


@dataclass(frozen=True)
class Cell:
    """One declared cell.

    Parameters
    ----------
    name : str
        The cell id.
    law : str
        The law it draws.
    oracle : bool
        Whether it reads the true curves instead of a fit.
    replicates : int
        Its declared draws.
    survival, censoring : str
        Each run's role: :data:`SIZE` (gated at the Wilson upper limit), :data:`POWER` (gated
        at the Wilson lower limit) or :data:`READING` (declared, no gate).
    mutation : str or None
        The deliberate error of a mutation control, read through ``pit_reading``'s hook.
    """

    name: str
    law: str
    oracle: bool
    replicates: int
    survival: str
    censoring: str
    mutation: str | None = None

    def role(self, run: str) -> str:
        """The role of one run."""
        return self.survival if run == "survival" else self.censoring

    def null(self, run: str) -> bool:
        """Whether the run's curve is correctly specified, so its rejection rate is a size."""
        law = laws.LAWS[self.law]
        if self.mutation is not None:
            return False
        if run == "survival":
            return law.event == "cox"
        return law.censoring_kind == "cox"


#: Whether F3 and O3 are gated (``SIZE``) or declared readings. P0 decided it (plan Q4:
#: readings if P0's oracle rate on Ch exceeds 0.055 at ``m = 10``; it read .0542/.0524), so
#: both are gated.
HEAVY_ROLE: Final[str] = SIZE
SIZE_REPLICATES: Final[int] = 3_000
POWER_REPLICATES: Final[int] = 1_000
MUTATION_REPLICATES: Final[int] = 500

CELLS: Final[Mapping[str, Cell]] = {
    cell.name: cell
    for cell in (
        Cell("F1", "C", False, SIZE_REPLICATES, SIZE, SIZE),
        Cell("F2", "Cc", False, SIZE_REPLICATES, SIZE, SIZE),
        Cell("F3", "Ch", False, SIZE_REPLICATES, HEAVY_ROLE, HEAVY_ROLE),
        Cell("O1", "C", True, SIZE_REPLICATES, SIZE, SIZE),
        Cell("O2", "Cc", True, SIZE_REPLICATES, SIZE, SIZE),
        Cell("O3", "Ch", True, SIZE_REPLICATES, HEAVY_ROLE, HEAVY_ROLE),
        Cell("D1", "NPH", False, POWER_REPLICATES, POWER, READING),
        Cell("D2", "INT", False, POWER_REPLICATES, READING, READING),
        Cell("D3", "CW", False, POWER_REPLICATES, READING, POWER),
        Cell("D4", "NPHc", False, POWER_REPLICATES, POWER, READING),
        Cell("D5", "INTc", False, POWER_REPLICATES, READING, READING),
        Cell("D6", "CWc", False, POWER_REPLICATES, READING, POWER),
        Cell("M1", "C", False, MUTATION_REPLICATES, POWER, POWER, mutation="no_spreading"),
    )
}

#: The gates: a size rate's 95% Wilson upper limit at most :data:`SIZE_CEILING`, a power
#: rate's lower limit at least :data:`POWER_FLOOR`, the mutation's at least
#: :data:`MUTATION_FLOOR`. A D cell's size reading above :data:`SIZE_CEILING` at its lower
#: limit is a defect suspect.
SIZE_CEILING: Final[float] = 0.075
POWER_FLOOR: Final[float] = 0.75
MUTATION_FLOOR: Final[float] = 0.90
WILSON_Z: Final[float] = float(stats.norm.ppf(0.975))

#: Why a declared run is refused, or ``""`` once the pre-run decisions are made.
#: ``regenerate.py`` refuses a declared run while it is set. Empty: P0 fixed ``m``, the
#: reference and the role of F3 and O3, and Eric chose to proceed on the pooled oracle
#: evidence (plan Q6, 2026-12-02).
DECLARATION_PENDING: Final[str] = ""

#: The independent oracle readings of ``C`` at ``m = 10`` under the chi-square reference, 20,000
#: draws each, ``(survival, censoring)`` rejection rates: the abandoned seed root, P0's draws
#: and the Wald diagnosis's (plan rev 7, section 5). Their pool is the restated rule's input.
POOLED_ORACLE: Final[Mapping[str, tuple[float, float]]] = {
    "abandoned root": (0.0541, 0.0524),
    "P0": (0.05625, 0.05595),
    "diagnosis": (0.0524, 0.0532),
}
#: The draws of each oracle reading in :data:`POOLED_ORACLE`.
POOLED_DRAWS: Final[int] = 20_000
#: The restated rule's ceiling: the pooled point estimate and its Wilson lower limit both at
#: most this.
POOLED_CEILING: Final[float] = 0.055

FAMILY: Final[str] = "censored_pit"
#: Each cell's rows: one per run, and the ``either`` reading.
PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(f"{cell}__{reading}" for cell in CELLS for reading in (*RUNS, "either"))
}


def fits() -> int:
    """The declared run's fits (the oracle cells fit nothing)."""
    return sum(cell.replicates for cell in CELLS.values() if not cell.oracle)


# ---- seeds -------------------------------------------------------------------------------------

#: The named stream of each declared cell. No other cell, pilot or smoke reads one.
STREAMS: Final[Mapping[str, str]] = {name: f"x131-{name}" for name in CELLS}
#: The pilot P0's stream and a smoke's stream.
PILOT_STREAM: Final[str] = "x131-p0"
SMOKE_STREAM: Final[str] = "x131-smoke"

#: The primary phase: the sanity row on law ``C`` (module docstring).
PRIMARY_SCENARIO: Final[str] = "C"
#: The risk difference at ``t80`` of law ``C``, as the fit names it.
PRIMARY_ESTIMAND: Final[str] = f"ate_regimen[1 vs 0 @ t={TARGET_TIME['C']:g}]"
PRIMARY_REPLICATES: Final[int] = 1_000
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {PRIMARY_SCENARIO: (PRIMARY_ESTIMAND,)}
SUBJECT: Final[str] = "cleverly-censored-pit"
#: The published table of every declared reading's count, rate, Wilson interval and verdict
#: (:func:`gate_verdicts`), written from the property rows' per-fit records.
GATES_ARTIFACT: Final[str] = "gates.csv"

STUDY = StudyRecord(
    name="censored PIT of continuous-time survival curves",
    slug="survival-calibration-continuous",
    artifacts=ROOT / "tests" / "canonical" / "survival_calibration_continuous",
    document="docs/technical-reference/method-evidence/survival-calibration-continuous.md",
    anchor="censored-pit-of-continuous-time-survival-curves",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=SUBJECT,
    reference=None,
    failure_bound={SUBJECT: 0.01},
    nuisance_count=3,
    modules=(
        "tests/studies/survival_calibration_continuous.py",
        "tests/studies/survival_calibration_continuous_properties.py",
        "tests/studies/_survival_calibration_laws.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.survival_calibration_continuous",
    properties_module="tests.studies.survival_calibration_continuous_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_ARTIFACT,),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "folds": N_FOLDS,
    "learners": 'CoxHazard("main") for the hazard and the censoring; main-terms logistic '
    "treatment model",
    "bins": BINS,
    "merge_events": MERGE_EVENTS,
    "level": LEVEL,
    "reference": "chi-square (the shipped _pit reference)",
    "target_times": dict(TARGET_TIME),
    "switch_sizes": dict(laws.SWITCH),
    "cells": {
        name: {
            "law": cell.law,
            "oracle": cell.oracle,
            "replicates": cell.replicates,
            "survival": cell.survival,
            "censoring": cell.censoring,
            "mutation": cell.mutation,
        }
        for name, cell in CELLS.items()
    },
    "size_gate": f"95% Wilson upper limit <= {SIZE_CEILING}",
    "power_gate": f"95% Wilson lower limit >= {POWER_FLOOR}",
    "mutation_gate": f"95% Wilson lower limit >= {MUTATION_FLOOR}",
    "withheld": "a rejection in a size reading, none in a power or mutation reading",
    "heavy_role": HEAVY_ROLE,
    "primary": f"sanity row: {PRIMARY_REPLICATES} fits of law C, {PRIMARY_ESTIMAND}",
    "streams": dict(STREAMS),
}


def _digest(*labels: str | int) -> int:
    joined = "\x1f".join(str(label) for label in labels)
    return int.from_bytes(hashlib.blake2b(joined.encode("utf-8"), digest_size=8).digest(), "big")


def sample_seed(stream: str, group: str, index: int) -> int:
    """The 64-bit draw seed of replicate ``index`` of ``group`` (a cell, or a pilot group).

    ``SeedSequence`` mixes the study's entropy with the label's hash; two words make the seed
    64 bits, so the ~10^5 seeds of the run and the pilot are distinct with overwhelming
    probability, which the design test checks rather than assumes.
    """
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(_digest("sample", stream, group, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def fit_seed(stream: str, group: str, index: int) -> int:
    """The fit's ``random_state`` (its folds) for one key: a separate 32-bit stream."""
    return stream_seed(STUDY, "fit", stream, group, index)


# ---- the fit -----------------------------------------------------------------------------------


def treatment_model() -> Any:
    """The main-terms logistic treatment model."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        [("scale", StandardScaler()), ("model", LogisticRegression(C=np.inf, max_iter=2000))]
    )


def estimator(law: str, seed: int) -> ContinuousSurvivalTMLE:
    """The study's fit of one law, seeded with the key's fit seed."""
    competing = laws.LAWS[law].competing
    return ContinuousSurvivalTMLE(
        (TARGET_TIME[law],),
        causes={1: "1", 2: "2"} if competing else None,
        cross_fit=True,
        n_folds=N_FOLDS,
        hazard_library=(CoxHazard("main"),),
        censoring_library=(CoxHazard("main"),),
        treatment_learner=treatment_model(),
        random_state=seed,
    )


def fit(law: str, frame: pd.DataFrame, seed: int) -> Any:
    """Fit one sample of ``law``; warnings are recorded by the caller's loop, not raised."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(law, seed).fit(
            frame,
            time="time",
            event="event",
            treatment=laws.TREATMENT,
            baseline=list(laws.COVARIATES),
        )


def draw(cell_law: str, index: int, stream: str, group: str) -> pd.DataFrame:
    """One sample of ``cell_law`` for replicate ``index`` of ``group`` on ``stream``."""
    return laws.draw(cell_law, N, sample_seed(stream, group, index))


# ---- one reading -------------------------------------------------------------------------------

#: The per-run fields of a record, each prefixed by the run.
RUN_FIELDS: Final[tuple[str, ...]] = (
    "p",
    "statistic",
    "df",
    "groups",
    "lowest_events",
    "observed_share",
    "withheld",
)
RECORD_COLUMNS: Final[tuple[str, ...]] = (
    "group",
    "law",
    "replicate",
    "stream",
    "oracle",
    "m",
    "n",
    "sample_seed",
    "fit_seed",
    "grid_end",
    "seconds",
    *(f"{run}_{field}" for run in RUNS for field in RUN_FIELDS),
    "event_share",
    "either_rejects",
)


def run_fields(reading: _pit.PITReading) -> dict[str, Any]:
    """The record fields of one run's reading."""
    groups = reading.groups
    lowest = int(np.sum(reading.events_per_bin[groups[0][0] : groups[0][1]])) if groups else 0
    return {
        "p": math.nan if reading.p_value is None else float(reading.p_value),
        "statistic": math.nan if reading.statistic is None else float(reading.statistic),
        "df": 0 if reading.df is None else int(reading.df),
        "groups": len(groups),
        "lowest_events": lowest,
        "observed_share": reading.observed / reading.n,
        "withheld": reading.p_value is None,
    }


def rejects(p: float, role: str) -> bool:
    """Whether a run's reading counts as a rejection: a withheld test (``nan``) counts on the
    unfavourable side of its gate, a rejection in a size reading and none otherwise."""
    if math.isnan(p):
        return role == SIZE
    return p < LEVEL


def _record(
    readings: Mapping[_pit.Curve, _pit.PITReading], base: Mapping[str, Any]
) -> dict[str, Any]:
    row = dict(base)
    for run in RUNS:
        for field, value in run_fields(readings[run]).items():
            row[f"{run}_{field}"] = value
    row["event_share"] = row["survival_observed_share"]
    p = [row[f"{run}_p"] for run in RUNS]
    row["either_rejects"] = bool(any(not math.isnan(v) and v < LEVEL for v in p))
    return row


def fit_arrays(result: Any, run: str) -> tuple[np.ndarray, np.ndarray]:
    """The record's ``(before, through)`` arrays of one run, as the public reading picks them."""
    record = result.record
    if run == "survival":
        return (
            np.asarray(record.survival_before_time, dtype=float),
            np.asarray(record.survival_through_time, dtype=float),
        )
    return (
        np.asarray(record.retention_at_time, dtype=float),
        np.asarray(record.retention_through_time, dtype=float),
    )


def read_fit(
    result: Any,
    frame: pd.DataFrame,
    ms: Sequence[int],
    base: Mapping[str, Any],
    mutation: str | None = None,
) -> list[dict[str, Any]]:
    """One record per ``m``: both runs of the test on the fit's own out-of-fold curves."""
    time_ = frame["time"].to_numpy(dtype=float)
    status = frame["event"].to_numpy(dtype=int)
    grid_end = float(result.record.grid_end)
    last = survival_diagnostics._last(result)
    arrays = {run: fit_arrays(result, run) for run in RUNS}
    rows = []
    for m in ms:
        readings = {
            run: _pit.pit_reading(
                *arrays[run],
                time_,
                status,
                grid_end,
                run,
                BINS,
                m,
                last=last,
                _mutation=cast("_pit.Mutation | None", mutation),
            )
            for run in RUNS
        }
        rows.append(_record(readings, {**base, "m": m, "grid_end": grid_end}))
    return rows


def oracle_arrays(
    law: str, frame: pd.DataFrame
) -> tuple[float, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """The draw's cut and the true curves' ``(before, through)`` arrays of each run.

    The cut ``u_M`` is the largest observed time at or before ``t80``, as the engine's grid
    ends; each row reads the true curves at ``min(T~, u_M)``. The curves are continuous, so
    the values before and through a time are equal.
    """
    time_ = frame["time"].to_numpy(dtype=float)
    grid_end = float(time_[time_ <= TARGET_TIME[law]].max())
    survival, censoring = laws.true_curves(law, frame, np.minimum(time_, grid_end))
    return grid_end, {"survival": (survival, survival), "censoring": (censoring, censoring)}


def read_oracle(
    law: str, frame: pd.DataFrame, ms: Sequence[int], base: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """One record per ``m``: both runs of the test on the true curves of one draw."""
    time_ = frame["time"].to_numpy(dtype=float)
    status = frame["event"].to_numpy(dtype=int)
    grid_end, arrays = oracle_arrays(law, frame)
    rows = []
    for m in ms:
        readings = {
            run: _pit.pit_reading(
                *arrays[run],
                time_,
                status,
                grid_end,
                run,
                BINS,
                m,
                last=TARGET_TIME[law],
            )
            for run in RUNS
        }
        rows.append(_record(readings, {**base, "m": m, "grid_end": grid_end}))
    return rows


def key_records(
    group: str,
    law: str,
    index: int,
    stream: str,
    *,
    oracle: bool,
    ms: Sequence[int] = (MERGE_EVENTS,),
    mutation: str | None = None,
    frame: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """The records of one key: draw (unless given), fit or read the truth, read at each ``m``."""
    if frame is None:
        frame = draw(law, index, stream, group)
    base: dict[str, Any] = {
        "group": group,
        "law": law,
        "replicate": index,
        "stream": stream,
        "oracle": oracle,
        "n": len(frame),
        "sample_seed": sample_seed(stream, group, index),
        "fit_seed": -1 if oracle else fit_seed(stream, group, index),
    }
    start = time.perf_counter()
    if oracle:
        rows = read_oracle(law, frame, ms, base)
    else:
        result = fit(law, frame, int(base["fit_seed"]))
        rows = read_fit(result, frame, ms, base, mutation)
    seconds = time.perf_counter() - start
    for row in rows:
        row["seconds"] = seconds
    return rows


def cell_records(
    cell: str, index: int, stream: str | None = None, frame: pd.DataFrame | None = None
) -> list[dict[str, Any]]:
    """The declared record of replicate ``index`` of ``cell`` (at :data:`MERGE_EVENTS`)."""
    spec = CELLS[cell]
    return key_records(
        cell,
        spec.law,
        index,
        STREAMS[cell] if stream is None else stream,
        oracle=spec.oracle,
        mutation=spec.mutation,
        frame=frame,
    )


# ---- the primary phase --------------------------------------------------------------------------


def primary_truth() -> float:
    """The exact risk difference at ``t80`` of law ``C``: ``E_L[S(t | 0, L) - S(t | 1, L)]``.

    The baseline law is the population's, not the treated or the control arm's; the sum is
    Gauss-Hermite over ``(L1, L2)`` and exact over ``L3``.
    """
    points, weights = np.polynomial.hermite_e.hermegauss(laws.QUADRATURE_NODES)
    weights = weights / weights.sum()
    l1, l2 = (v.ravel() for v in np.meshgrid(points, points, indexing="ij"))
    w12 = np.outer(weights, weights).ravel()
    law = laws.LAWS[PRIMARY_SCENARIO]
    t = np.asarray(TARGET_TIME[PRIMARY_SCENARIO])
    risk = {}
    for a in (0.0, 1.0):
        total = 0.0
        for l3 in (0.0, 1.0):
            event, _ = laws.cumulative_hazards(
                law, t, np.full(l1.size, a), l1, l2, np.full(l1.size, l3)
            )
            total += 0.5 * float(np.sum(w12 * (1.0 - np.exp(-event))))
        risk[a] = total
    return risk[1.0] - risk[0.0]


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with its exact truth."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return laws.draw(scenario, n, seed), {PRIMARY_ESTIMAND: primary_truth()}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """The risk difference of one fit of law ``C`` as a primary row."""
    result = fit(scenario, frame, seed)
    # The published study ID rounds law C's time. The fit uses the declared float.
    key = contrast_name("ate_regimen", "1", "0", None, TARGET_TIME[scenario])
    estimate = result[key]
    low, high = (float(value) for value in estimate.ci)
    reference = float(truth_map[PRIMARY_ESTIMAND])
    return [
        {
            "implementation": SUBJECT,
            "scenario": scenario,
            "replicate": replicate,
            "n": int(result.n),
            "estimand": PRIMARY_ESTIMAND,
            "truth": reference,
            "estimate": float(estimate.psi),
            "inference_estimate": float(estimate.psi),
            "std_error": float(estimate.std_error),
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= reference <= high),
            "initial_estimate": float(result.initial_estimates[key]),
        }
    ]


def _primary_draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, index, n = key
    return draw_scenario(scenario, n, index)


def _primary_fit(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, index, _ = key
    frame, truth_map = drawn
    return primary_rows(frame, truth_map, scenario, index, replicate_seed(STUDY, scenario, index))


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every primary replication of the sanity row."""
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario in STUDY.scenarios for index in range(replicates)],
        _primary_fit,
        draw=_primary_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


# ---- the gates ---------------------------------------------------------------------------------


def wilson(k: int | np.ndarray, r: int, z: float = WILSON_Z) -> tuple[Any, Any]:
    """The 95% Wilson interval of ``k`` successes in ``r`` trials."""
    p = np.asarray(k, dtype=float) / r
    denominator = 1.0 + z * z / r
    centre = (p + z * z / (2.0 * r)) / denominator
    half = z * np.sqrt(p * (1.0 - p) / r + z * z / (4.0 * r * r)) / denominator
    return centre - half, centre + half


def size_passes(k: int, r: int) -> bool:
    """A size gate: the Wilson upper limit at most :data:`SIZE_CEILING`."""
    return bool(wilson(k, r)[1] <= SIZE_CEILING)


def power_passes(k: int, r: int, floor: float = POWER_FLOOR) -> bool:
    """A power gate: the Wilson lower limit at least ``floor``."""
    return bool(wilson(k, r)[0] >= floor)


def size_pass_probability(r: int, rate: float) -> float:
    """``P(Wilson upper <= SIZE_CEILING)`` at a true rejection rate, exact binomial."""
    k = np.arange(r + 1)
    ok = wilson(k, r)[1] <= SIZE_CEILING
    return float(stats.binom.pmf(k[ok], r, rate).sum())


def power_pass_probability(r: int, rate: float, floor: float = POWER_FLOOR) -> float:
    """``P(Wilson lower >= floor)`` at a true rejection rate, exact binomial."""
    k = np.arange(r + 1)
    ok = wilson(k, r)[0] >= floor
    return float(stats.binom.pmf(k[ok], r, rate).sum())


def gated_readings() -> list[tuple[str, str, str]]:
    """``(cell, run, role)`` of every gated reading: size, power and the mutation's."""
    return [
        (cell.name, run, cell.role(run))
        for cell in CELLS.values()
        for run in RUNS
        if cell.role(run) in (SIZE, POWER)
    ]


def family_pass_probability(size: float, power: float, mutation: float = 0.999) -> float:
    """The chance that every gate passes, the gates independent, at a common true size,
    power and mutation rejection rate."""
    total = 1.0
    for cell, _run, role in gated_readings():
        spec = CELLS[cell]
        if spec.mutation is not None:
            total *= power_pass_probability(spec.replicates, mutation, MUTATION_FLOOR)
        elif role == SIZE:
            total *= size_pass_probability(spec.replicates, size)
        else:
            total *= power_pass_probability(spec.replicates, power)
    return total


def reading_verdict(cell: Cell, reading: str, k: int, r: int) -> dict[str, Any]:
    """One declared reading's count, rate, Wilson interval and verdict from ``k`` rejections
    in ``r`` fits; :func:`gate_verdicts` and the property summary both read it."""
    role = READING if reading == "either" else cell.role(reading)
    low, high = (float(v) for v in wilson(k, r))
    if role == SIZE:
        verdict = "pass" if size_passes(k, r) else "red"
    elif role == POWER:
        floor = MUTATION_FLOOR if cell.mutation is not None else POWER_FLOOR
        verdict = "pass" if power_passes(k, r, floor) else "red"
    elif reading != "either" and cell.null(reading) and low > SIZE_CEILING:
        verdict = "defect suspect"
    else:
        verdict = "reading"
    return {
        "cell": cell.name,
        "reading": reading,
        "role": role,
        "replicates": r,
        "rejections": k,
        "rate": k / r,
        "wilson_low": low,
        "wilson_high": high,
        "verdict": verdict,
    }


def gate_verdicts(records: pd.DataFrame) -> pd.DataFrame:
    """Each declared reading's count, rate, Wilson interval and verdict from the run's records.

    ``records`` holds :data:`RECORD_COLUMNS` rows at :data:`MERGE_EVENTS`, one per key.
    """
    out = []
    for cell in CELLS.values():
        rows = records.loc[records["group"] == cell.name]
        r = len(rows)
        if r == 0:
            continue
        for reading in (*RUNS, "either"):
            if reading == "either":
                k = int(rows["either_rejects"].sum())
            else:
                role = cell.role(reading)
                k = int(sum(rejects(p, role) for p in rows[f"{reading}_p"]))
            out.append(reading_verdict(cell, reading, k, r))
    return pd.DataFrame(out)


__all__ = [
    "CELLS",
    "CONFIGURATION",
    "DECLARATION_PENDING",
    "FAMILY",
    "MERGE_EVENTS",
    "PROPERTY_CELLS",
    "RECORD_COLUMNS",
    "STREAMS",
    "STUDY",
    "TARGET_TIME",
    "Cell",
    "cell_records",
    "draw_and_fit",
    "draw_from_seed",
    "draw_scenario",
    "estimator",
    "fit",
    "gate_verdicts",
    "key_records",
    "primary_truth",
    "read_fit",
    "read_oracle",
    "reading_verdict",
    "sample_seed",
]
