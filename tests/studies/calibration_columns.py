r"""Evidence for the global calibration tests under models with many columns (``calibration-columns``).

The subjects are the two tests that :func:`cleverly.survival.censored_pit` prints about the hazard
models of a continuous-time fit: the censored probability integral transform of a
``ContinuousSurvivalTMLE`` (``censored_pit``) and that of the paths of a
``ContinuousLongitudinalTMLE`` (``path_pit``). Both read a cross-fitted curve as if it were known.
A correct model with ``d`` columns leaves an error whose square moves the statistic by a
noncentrality of order ``d**2 / n``, so a wide correct model fails the test too often. The two
studies that validated the tests fitted three and seven columns. This one fits as many as the
default library of either estimator can choose, and holds the size and the power to the same gates
(X344 plan rev 5, section 5, plans repository).

**Laws and reading.** Those of :mod:`tests.studies.survival_calibration_continuous` and
:mod:`tests.studies.longitudinal_calibration`: ten folds, ten bins, the shipped merge, the level
0.05. Only the columns change. An added covariate is standard normal, independent of the rest and
in no hazard. An added function is the cosine of a random linear form of the three covariates of
the law, drawn anew for every sample, and joins the fit as a covariate.

**The fit** stops after the nuisance phase, because the readings take their curves before any
targeting: ``ContinuousSurvivalTMLE._initial``, and the hazard fits and the clock pass of
``ContinuousLongitudinalTMLE``. :func:`matches_the_full_fit` compares the two routes.

=========  ===================  =====  ==========  ===============  =====  =======================
cells      law                  n      covariates  library          d      gated readings
=========  ===================  =====  ==========  ===============  =====  =======================
S1 to S3   C, Cc, Ch            2,000  8           interaction      16     size, both curves
S4         C                    2,000  3, 13 fns   main             16     size, both curves
S5         C                    8,000  16          interaction      32     size, both curves
D1 to D3   C, Cc, Ch            2,000  8           default          to 16  size, both curves
P1, P2     NPH, NPHc            2,000  8           interaction      16     power, survival
P3, P4     CW, CWc              2,000  8           interaction      16     power, censoring
R1 to R4   the four, registered 2,000  8           default          to 16  none
R5 to R8   the four, as P       2,000  8           default          to 16  none
K1         C                    2,000  3, 42 fns   main             45     control, both curves
T1         CT                   2,000  3           interaction      14     size, both clocks
T2         CTn-d                4,000  3           interaction      14     power, survival
T3         CTn-c                8,000  3           interaction      14     power, censoring
T4         CT                   2,000  3           default          to 14  size, both clocks
K2         CT                   2,000  41          main             45     control, both clocks
=========  ===================  =====  ==========  ===============  =====  =======================

``d`` counts the columns beside the treatment's own. The default library fits none, one or two for
each covariate, by the member that a fold chooses. A member of the treatment alone omits what the
law's hazards read, so the study publishes the share of the fold models of each member. A continuous-time longitudinal model reads
four columns of the visits beside the covariates. The visit clock has no global verdict, so its
readings carry no gate.

**The switch of the wrong laws.** At the registered switches the wide models detect less, so the
power cells run at a stated larger switch, and R1 to R4 publish what the default library detects at
the registered ones. The rule was fixed before any pilot of it ran: start at the registered switch,
fit 400 samples of the cell on seeds of their own, and raise the switch by 0.1 while they reject
less than 0.85, at most ten times. Each step recomputes the target time of the law.
:mod:`tests.studies.calibration_columns_pilot` runs it, and :data:`PILOT_ARTIFACT` holds every step.

=====  ==================  ======================================  ==============
law    registered switch   share rejected, by switch               declared switch
=====  ==================  ======================================  ==============
NPH    0.8                 .950                                    0.8
NPHc   1.2                 .928                                    1.2
CW     1.1                 .588, .750, .898                        1.3
CWc    1.2                 .513, .733, .808, .885                  1.5
=====  ==================  ======================================  ==============

NPH and NPHc passed at the registered switch, so R5 and R6 repeat R1 and R2 on seeds of their own.

**Gates.** Size: the 95% Wilson upper limit is at most 0.075. Power: the lower limit is at least
0.75. Control: the lower limit is above 0.075, so the study can see the failure that the caps guard
against. A withheld test counts on the unfavourable side of its gate.

**Red-cell reading, declared before any run.** A failed cell is a result. No ceiling moves and no
cell reruns. :func:`outcome` states what follows for each row of the registry. A failed size, power
or default-library cell gives the row the caps of the cells it had before this study. A failed
default-library cell counts although the wide cells pass, because the wide cap would license the fit
that failed. A control with one failed reading gives those caps to both curves of its test and stops
the change until the difference from its pilot is explained.

:func:`final_outcome` reads the published tables, and three more red results have an answer there.
Outside the controls, an ungated reading of a correct model whose lower limit is above 0.075 is a
defect suspect and is red. It gives the row of its curve the committed caps until it is diagnosed.
The verdict of a gated reading and of a possible suspect is its ``passed`` after the failure
accounting, so one with too many lost fits, or one that its lost fits could turn, is red. The other
readings have no verdict to lose. The visit clock has no global row, so a suspect there moves
no cap. A cell with a one-member library is evidence for
its declared width alone. If one of its keys fitted another width, member or number of models
(:func:`width_faults`), each row that cites the cell keeps the committed caps and stops until the
fault is explained. A red primary row stops every change until the fit is diagnosed. The study publishes a red
result (``publication_policy="reporting"``), and each red cell then names the row that owns it.

**Comparator.** None. No maintained package computes a censored calibration test.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import time
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from cleverly.survival import _path_calibration, _pit
from cleverly.survival import diagnostics as survival_diagnostics
from cleverly.survival.cox import CoxHazard, default_library
from cleverly.survival.longitudinal import ContinuousLongitudinalData, _Fit
from cleverly.survival.result import contrast_name
from tests.parallel import STUDY_JOBS
from tests.studies import _longitudinal_calibration_laws as path_laws
from tests.studies import _survival_calibration_laws as laws
from tests.studies import longitudinal_calibration as path_study
from tests.studies import survival_calibration_continuous as pit_study
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

N: Final[int] = 2_000
N_FOLDS: Final[int] = 10
BINS: Final[int] = pit_study.BINS
LEVEL: Final[float] = pit_study.LEVEL
SEED: Final[int] = 2026122821
RESAMPLING_SEED: Final[int] = 2026122822

#: Why a declared run is refused, or ``""`` once the pre-run decisions are made.
DECLARATION_PENDING: Final[str] = ""

#: The switch of each power cell's law and the target time at it (:func:`laws.t80`), as the step-up
#: rule set them.
RAISED: Final[Mapping[str, tuple[float, float]]] = {
    "NPH": (0.8, 1.146181),
    "NPHc": (1.2, 0.886313),
    "CW": (1.3, 1.039213),
    "CWc": (1.5, 0.831448),
}
#: Every step of the rule (:mod:`tests.studies.calibration_columns_pilot`).
PILOT_ARTIFACT: Final[Path] = Path(__file__).with_name("calibration_columns_pilot.json")

# ---- cells -------------------------------------------------------------------------------------

SIZE: Final = pit_study.SIZE
POWER: Final = pit_study.POWER
READING: Final = pit_study.READING
#: A correct model that must fail the test too often.
CONTROL: Final = "control"
CURVES: Final[tuple[str, ...]] = ("survival", "censoring")
CLOCKS: Final[tuple[str, ...]] = path_study.CLOCKS
LIBRARIES: Final[Mapping[str, tuple[CoxHazard, ...]]] = {
    "main": (CoxHazard("main"),),
    "interaction": (CoxHazard("interaction"),),
    "default": tuple(default_library()),
}
#: The columns that a continuous-time longitudinal model reads of the visits.
VISIT_COLUMNS: Final[int] = 4


@dataclass(frozen=True)
class Cell:
    """One declared cell.

    Parameters
    ----------
    name : str
        The cell id.
    law : str
        The law it draws, a name of either calibration study.
    library : {"main", "interaction", "default"}
        The hazard library of every clock.
    replicates : int
        Its declared draws.
    roles : Mapping
        ``{clock: role}`` of the gated readings. The other clocks are readings.
    n : int
        The rows, or the units of a longitudinal law.
    noise : int
        The added independent covariates.
    functions : int
        The added bounded functions of the law's covariates.
    raised : tuple of float or None
        The switch of a wrong law and the target time at it. ``None`` reads the registered pair.
    """

    name: str
    law: str
    library: str
    replicates: int
    roles: Mapping[str, str]
    n: int = N
    noise: int = 0
    functions: int = 0
    raised: tuple[float, float] | None = None

    @property
    def paths(self) -> bool:
        """Whether the cell fits the longitudinal estimator."""
        return path_study.is_ct(self.law)

    @property
    def clocks(self) -> tuple[str, ...]:
        """The clocks that the fit gives."""
        return CLOCKS if self.paths else CURVES

    @property
    def added(self) -> tuple[str, ...]:
        """The names of the added covariates."""
        return tuple(f"X{index}" for index in range(self.noise + self.functions))

    @property
    def covariates(self) -> int:
        """The covariates of the fit, the added ones included."""
        return 3 + len(self.added)

    @property
    def columns(self) -> int:
        """The most columns beside the treatment's that a member of the library builds."""
        width = self.covariates + (VISIT_COLUMNS if self.paths else 0)
        return width * (1 if self.library == "main" else 2)

    @property
    def switch(self) -> float | None:
        """The switch of a wrong point law, or ``None``."""
        return laws.SWITCH.get(self.law) if self.raised is None else self.raised[0]

    @property
    def target_time(self) -> float:
        """The last time that the fit reads."""
        if self.paths:
            return float(path_study.CT_HORIZONS[-1])
        return pit_study.TARGET_TIME[self.law] if self.raised is None else self.raised[1]

    def role(self, clock: str) -> str:
        """The role of one clock's reading."""
        return self.roles.get(clock, READING)

    def null(self, clock: str) -> bool:
        """Whether the clock's model is correct, so its rejection rate is a size."""
        if self.paths:
            return {"CTn-d": "survival", "CTn-c": "censoring"}.get(self.law) != clock
        law = laws.LAWS[self.law]
        return (law.event if clock == "survival" else law.censoring_kind) == "cox"


SIZE_REPLICATES: Final[int] = 3_000
OTHER_REPLICATES: Final[int] = 1_000
_BOTH_SIZE: Final[Mapping[str, str]] = dict.fromkeys(CURVES, SIZE)
_BOTH_CONTROL: Final[Mapping[str, str]] = dict.fromkeys(CURVES, CONTROL)
#: The wrong point laws, each with the curve that it breaks.
BROKEN: Final[Mapping[str, str]] = {
    "NPH": "survival",
    "NPHc": "survival",
    "CW": "censoring",
    "CWc": "censoring",
}

_CELLS: tuple[Cell, ...] = (
    Cell("S1", "C", "interaction", SIZE_REPLICATES, _BOTH_SIZE, noise=5),
    Cell("S2", "Cc", "interaction", SIZE_REPLICATES, _BOTH_SIZE, noise=5),
    Cell("S3", "Ch", "interaction", SIZE_REPLICATES, _BOTH_SIZE, noise=5),
    Cell("S4", "C", "main", SIZE_REPLICATES, _BOTH_SIZE, functions=13),
    Cell("S5", "C", "interaction", SIZE_REPLICATES, _BOTH_SIZE, n=8_000, noise=13),
    Cell("D1", "C", "default", SIZE_REPLICATES, _BOTH_SIZE, noise=5),
    Cell("D2", "Cc", "default", SIZE_REPLICATES, _BOTH_SIZE, noise=5),
    Cell("D3", "Ch", "default", SIZE_REPLICATES, _BOTH_SIZE, noise=5),
    *(
        Cell(
            f"P{index}",
            law,
            "interaction",
            OTHER_REPLICATES,
            {curve: POWER},
            noise=5,
            raised=RAISED[law],
        )
        for index, (law, curve) in enumerate(BROKEN.items(), start=1)
    ),
    *(
        Cell(f"R{index}", law, "default", OTHER_REPLICATES, {}, noise=5)
        for index, law in enumerate(BROKEN, start=1)
    ),
    *(
        Cell(f"R{index}", law, "default", OTHER_REPLICATES, {}, noise=5, raised=RAISED[law])
        for index, law in enumerate(BROKEN, start=5)
    ),
    Cell("K1", "C", "main", OTHER_REPLICATES, _BOTH_CONTROL, functions=42),
    Cell("T1", "CT", "interaction", SIZE_REPLICATES, _BOTH_SIZE),
    Cell("T2", "CTn-d", "interaction", OTHER_REPLICATES, {"survival": POWER}, n=4_000),
    Cell("T3", "CTn-c", "interaction", OTHER_REPLICATES, {"censoring": POWER}, n=8_000),
    Cell("T4", "CT", "default", SIZE_REPLICATES, _BOTH_SIZE),
    Cell("K2", "CT", "main", OTHER_REPLICATES, _BOTH_CONTROL, noise=38),
)
CELLS: Final[Mapping[str, Cell]] = {cell.name: cell for cell in _CELLS}

FAMILY: Final[str] = "calibration_columns"
PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(f"{cell.name}__{clock}" for cell in _CELLS for clock in cell.clocks)
}


@dataclass(frozen=True)
class Support:
    """The cells behind the caps of one registry row.

    Parameters
    ----------
    size, power : tuple of str
        The cells that fit the width of the cap on every fold.
    default : tuple of str
        The cells of the default library, which must pass beside them.
    control : str
        The control of the test.
    """

    size: tuple[str, ...]
    power: tuple[str, ...]
    default: tuple[str, ...]
    control: str

    @property
    def cells(self) -> tuple[str, ...]:
        """Every cell whose reading of the row's curve must pass."""
        return (*self.size, *self.power, *self.default)


#: ``(instrument, curve)`` to the cells that support the caps of the row.
ROWS: Final[Mapping[tuple[str, str], Support]] = {
    ("censored_pit", "survival"): Support(
        ("S1", "S2", "S3", "S4", "S5"), ("P1", "P2"), ("D1", "D2", "D3"), "K1"
    ),
    ("censored_pit", "censoring"): Support(
        ("S1", "S2", "S3", "S4", "S5"), ("P3", "P4"), ("D1", "D2", "D3"), "K1"
    ),
    ("path_pit", "survival"): Support(("T1",), ("T2",), ("T4",), "K2"),
    ("path_pit", "censoring"): Support(("T1",), ("T3",), ("T4",), "K2"),
}

#: What a row gets (:func:`outcome`).
NEW: Final = "new caps"
COMMITTED: Final = "caps of the committed cells"
STOP: Final = "caps of the committed cells, and stop"


def outcome(passed: Mapping[str, bool]) -> dict[tuple[str, str], str]:
    """What each registry row gets from the gated readings, as declared before any run.

    Parameters
    ----------
    passed : Mapping
        ``{"<cell>__<clock>": passed}`` for every gated reading.

    Returns
    -------
    dict
        ``(instrument, curve)`` to :data:`NEW`, :data:`COMMITTED` or :data:`STOP`.
    """
    found = {}
    for (instrument, curve), support in ROWS.items():
        if not all(passed[f"{support.control}__{other}"] for other in CURVES):
            found[instrument, curve] = STOP
        elif all(passed[f"{cell}__{curve}"] for cell in support.cells):
            found[instrument, curve] = NEW
        else:
            found[instrument, curve] = COMMITTED
    return found


def suspect(cell: Cell, clock: str) -> bool:
    """Whether a reading has no gate and must still not reject too often.

    It reads a correct model outside the controls.
    """
    return cell.role(clock) == READING and cell.null(clock) and CONTROL not in cell.roles.values()


def final_outcome(
    properties: pd.DataFrame, records: pd.DataFrame, *, primary_passed: bool
) -> dict[tuple[str, str], str]:
    """What each registry row gets from the published tables, as declared before any run.

    Parameters
    ----------
    properties : pandas.DataFrame
        ``properties.csv``, whose ``passed`` is the verdict after the failure accounting.
    records : pandas.DataFrame
        The record of every key (:data:`RECORD_COLUMNS`), which :func:`width_faults` reads.
    primary_passed : bool
        Whether every gate of the primary row passed.

    Returns
    -------
    dict
        As :func:`outcome`.
    """
    if not primary_passed:
        return dict.fromkeys(ROWS, STOP)
    passed = dict(zip(properties["cell"], properties["passed"].astype(bool), strict=True))
    found = outcome(passed)
    for cell in _CELLS:
        for clock in cell.clocks:
            row = ("path_pit" if cell.paths else "censored_pit", clock)
            red = suspect(cell, clock) and not passed[f"{cell.name}__{clock}"]
            if red and found.get(row) == NEW:
                found[row] = COMMITTED
    faulty = {name.split("__", 1)[0] for name in width_faults(records)}
    # A cell with no record is no evidence of a width either.
    present = set(records["group"])
    faulty |= {c.name for c in _CELLS if c.library != "default" and c.name not in present}
    for row, support in ROWS.items():
        if faulty & {*support.cells, support.control}:
            found[row] = STOP
    return found


def fits() -> int:
    """The nuisance fits of the declared run."""
    return sum(cell.replicates for cell in _CELLS)


# ---- seeds -------------------------------------------------------------------------------------

#: The named stream of each declared cell. No pilot or smoke reads one.
STREAMS: Final[Mapping[str, str]] = {name: f"x344-{name}" for name in CELLS}
PILOT_STREAM: Final[str] = "x344-step-up"
SMOKE_STREAM: Final[str] = "x344-smoke"

PRIMARY_SCENARIO: Final[str] = "C"
#: The full fit of the primary row: the default library with eight covariates.
PRIMARY_CELL: Final[str] = "D1"
PRIMARY_ESTIMAND: Final[str] = pit_study.PRIMARY_ESTIMAND
PRIMARY_REPLICATES: Final[int] = 1_000
PRIMARY_N: Final[int] = N
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {PRIMARY_SCENARIO: (PRIMARY_ESTIMAND,)}
SUBJECT: Final[str] = "cleverly-calibration-columns"
GATES_ARTIFACT: Final[str] = "gates.csv"

STUDY = StudyRecord(
    name="global calibration tests with many columns",
    slug="calibration-columns",
    artifacts=ROOT / "tests" / "canonical" / "calibration_columns",
    document="docs/technical-reference/method-evidence/calibration-columns.md",
    anchor="global-calibration-tests-with-many-columns",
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
        "tests/studies/calibration_columns.py",
        "tests/studies/calibration_columns_properties.py",
        "tests/studies/survival_calibration_continuous.py",
        "tests/studies/_survival_calibration_laws.py",
        "tests/studies/longitudinal_calibration.py",
        "tests/studies/_longitudinal_calibration_laws.py",
        "tests/studies/continuous_time_longitudinal_law.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.calibration_columns",
    properties_module="tests.studies.calibration_columns_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_ARTIFACT,),
    publication_policy="reporting",
)

SIZE_CEILING: Final[float] = pit_study.SIZE_CEILING
POWER_FLOOR: Final[float] = pit_study.POWER_FLOOR

CONFIGURATION: Final[Mapping[str, Any]] = {
    "folds": N_FOLDS,
    "bins": BINS,
    "merge_events": pit_study.MERGE_EVENTS,
    "level": LEVEL,
    "libraries": {name: [repr(member) for member in found] for name, found in LIBRARIES.items()},
    "fit": "the nuisance phase only",
    "cells": {
        cell.name: {
            "law": cell.law,
            "n": cell.n,
            "covariates": cell.covariates,
            "noise": cell.noise,
            "functions": cell.functions,
            "library": cell.library,
            "columns": cell.columns,
            "switch": cell.switch,
            "target_time": cell.target_time,
            "roles": dict(cell.roles),
            "replicates": cell.replicates,
        }
        for cell in _CELLS
    },
    "size_gate": f"95% Wilson upper limit <= {SIZE_CEILING}",
    "power_gate": f"95% Wilson lower limit >= {POWER_FLOOR}",
    "control_gate": f"95% Wilson lower limit > {SIZE_CEILING}",
    "withheld": "a rejection in a size reading and on a correct model, none elsewhere",
    "primary": f"sanity row: {PRIMARY_REPLICATES} full fits of {PRIMARY_CELL}, {PRIMARY_ESTIMAND}",
    "streams": dict(STREAMS),
}


def _digest(*labels: str | int) -> int:
    joined = "\x1f".join(str(label) for label in labels)
    return int.from_bytes(hashlib.blake2b(joined.encode("utf-8"), digest_size=8).digest(), "big")


def sample_seed(stream: str, group: str, index: int) -> int:
    """The 64-bit draw seed of replicate ``index`` of ``group`` on ``stream``."""
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(_digest("sample", stream, group, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def fit_seed(stream: str, group: str, index: int) -> int:
    """The fit's ``random_state`` for one key: a separate 32-bit stream."""
    return stream_seed(STUDY, "fit", stream, group, index)


# ---- one draw ----------------------------------------------------------------------------------


def draw(cell: Cell, seed: int) -> pd.DataFrame:
    """One sample of a cell: its law's draw, then the added covariates.

    The law reads ``seed`` as its own study does. The added columns read a child of it, one value
    per unit.
    """
    if cell.paths:
        frame = path_study.draw(cell.law, cell.n, seed).frame.reset_index(drop=True)
        unit = np.unique(frame["id"].to_numpy(), return_inverse=True)[1]
    else:
        law = laws.LAWS[cell.law]
        if cell.switch is not None:
            law = dataclasses.replace(law, size=cell.switch)
        frame = laws.draw(law, cell.n, seed)
        unit = np.arange(cell.n)
    if not cell.added:
        return frame
    rng = np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(1,)))
    noise = rng.normal(size=(int(unit.max()) + 1, cell.noise))[unit]
    base = frame[list(laws.COVARIATES)].to_numpy(dtype=float) if cell.functions else None
    parts = [noise]
    if base is not None:
        omega = rng.normal(scale=12.0, size=(base.shape[1], cell.functions))
        parts.append(np.cos(base @ omega + rng.uniform(0.0, 2.0 * np.pi, size=cell.functions)))
    added = pd.DataFrame(np.hstack(parts), columns=list(cell.added))
    return pd.concat([frame, added], axis=1)


# ---- the fits ----------------------------------------------------------------------------------


def estimator(cell: Cell, seed: int) -> Any:
    """The cell's estimator, with the cell's library for every clock."""
    library = LIBRARIES[cell.library]
    if cell.paths:
        built: Any = path_study.ct_estimator(path_study.CELLS["CF1"], seed)
        built.visit_library = library
    else:
        built = pit_study.estimator(cell.law, seed)
        built.horizons = (cell.target_time,)
    built.hazard_library = built.censoring_library = library
    return built


def columns(cell: Cell) -> dict[str, Any]:
    """The column arguments of the cell's full fit."""
    if not cell.paths:
        return {
            "time": "time",
            "event": "event",
            "treatment": laws.TREATMENT,
            "baseline": [*laws.COVARIATES, *cell.added],
        }
    named = dict(path_laws.CT_COLUMNS)
    named["baseline"] = [*named["baseline"], *cell.added]
    return named


def full_fit(cell: Cell, frame: pd.DataFrame, seed: int) -> Any:
    """The public fit of one sample, targeting included."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(cell, seed).fit(frame, **columns(cell))


Reading = _pit.PITReading | survival_diagnostics.CensoredPIT


def _pit_nuisances(
    cell: Cell, frame: pd.DataFrame, seed: int
) -> tuple[dict[str, Reading], dict[str, list[CoxHazard]]]:
    built = estimator(cell, seed)
    initial = built._initial(built._container(frame, **columns(cell)), seed)
    arrays = {
        "survival": (initial.survival_before_time, initial.survival_through_time),
        "censoring": (initial.retention_at_time, initial.retention_through_time),
    }
    readings: dict[str, Reading] = {
        curve: _pit.pit_reading(
            *arrays[curve],
            initial.T,
            initial.D,
            float(initial.grid[-1]),
            curve,  # type: ignore[arg-type]
            BINS,
            last=cell.target_time,
        )
        for curve in CURVES
    }
    sources = {"survival": initial.hazards.causes, "censoring": (initial.hazards.censoring,)}
    models = {
        curve: [entry.model for source in found for entry in source._entries.values()]
        for curve, found in sources.items()
    }
    return readings, models


def _path_nuisances(
    cell: Cell, frame: pd.DataFrame, seed: int
) -> tuple[dict[str, Reading], dict[str, list[CoxHazard]]]:
    built = estimator(cell, seed)
    data = ContinuousLongitudinalData.from_frame(frame, causes=built.causes, **columns(cell))
    fit = _Fit(built, data)
    cap = fit._cap_fits()[max(fit.caps)]
    result = path_study._standin(
        data, built, fit._clock_rows(cap), tuple(fit.caps), built.cross_fit, cap.records
    )
    clocks = _path_calibration.continuous_longitudinal_clocks(result)
    readings: dict[str, Reading] = {
        name: survival_diagnostics._path_pit(result, name, clock, BINS)
        for name, clock in clocks.items()
    }
    models = {
        "survival": [model for fold in cap.hazards for model in fold],
        "censoring": list(cap.censoring),
        "visit": list(cap.visit),
    }
    return readings, models


def nuisances(
    cell: Cell, frame: pd.DataFrame, seed: int
) -> tuple[dict[str, Reading], dict[str, list[CoxHazard]]]:
    """The readings of one sample after the nuisance phase, and the models behind each clock."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (_path_nuisances if cell.paths else _pit_nuisances)(cell, frame, seed)


def matches_the_full_fit(cell: Cell, frame: pd.DataFrame, seed: int) -> bool:
    """Whether the public reading of a full fit equals that of the nuisance phase, bit for bit."""
    public = survival_diagnostics.censored_pit(full_fit(cell, frame, seed))
    short, _ = nuisances(cell, frame, seed)
    return public.keys() == short.keys() and all(
        (public[clock].statistic, public[clock].df, public[clock].p_value)
        == (short[clock].statistic, short[clock].df, short[clock].p_value)
        for clock in short
    )


# ---- one key -----------------------------------------------------------------------------------

TERMS: Final[tuple[str, ...]] = ("treatment", "main", "interaction")
#: The fields of one clock's reading in a record. ``columns_min`` and ``columns_max`` are the
#: coefficients beside the treatment's over the fold models, ``models`` counts them, and the
#: three fields before it count those of each member of the default library: the treatment alone, the
#: main terms, and the main terms with the products of the treatment.
CLOCK_FIELDS: Final[tuple[str, ...]] = (
    "p",
    "statistic",
    "df",
    "observed_share",
    "columns_min",
    "columns_max",
    *(f"{terms}_models" for terms in TERMS),
    "models",
)
RECORD_COLUMNS: Final[tuple[str, ...]] = (
    "group",
    "law",
    "replicate",
    "stream",
    "n",
    "switch",
    "sample_seed",
    "fit_seed",
    "seconds",
    *(f"{clock}_{field}" for clock in CLOCKS for field in CLOCK_FIELDS),
)


def _number(value: float | None) -> float:
    return math.nan if value is None else float(value)


def _clock_record(reading: Any, models: Iterable[CoxHazard]) -> dict[str, float]:
    fitted = [(int(np.size(model.center_)) - 1, model.terms) for model in models]
    widths = [width for width, _ in fitted]
    return {
        "p": _number(reading.p_value),
        "statistic": _number(reading.statistic),
        "df": _number(reading.df),
        "observed_share": float(np.sum(reading.events_per_bin)) / reading.n,
        "columns_min": float(min(widths)),
        "columns_max": float(max(widths)),
        **{f"{each}_models": float(sum(terms == each for _, terms in fitted)) for each in TERMS},
        "models": float(len(fitted)),
    }


def key_record(
    cell: Cell, index: int, stream: str, *, group: str | None = None, frame: Any = None
) -> dict[str, Any]:
    """The record of one key: draw (unless given), fit the nuisances and read every clock.

    A pilot names its own ``group``; the declared run reads the cell's name.
    """
    group = cell.name if group is None else group
    row: dict[str, Any] = dict.fromkeys(RECORD_COLUMNS, math.nan)
    row |= {
        "group": group,
        "law": cell.law,
        "replicate": index,
        "stream": stream,
        "n": cell.n,
        "switch": _number(cell.switch),
        "sample_seed": sample_seed(stream, group, index),
        "fit_seed": fit_seed(stream, group, index),
    }
    if frame is None:
        frame = draw(cell, int(row["sample_seed"]))
    start = time.perf_counter()
    readings, models = nuisances(cell, frame, int(row["fit_seed"]))
    row["seconds"] = time.perf_counter() - start
    for clock, reading in readings.items():
        for field, value in _clock_record(reading, models[clock]).items():
            row[f"{clock}_{field}"] = value
    return row


# ---- the primary phase --------------------------------------------------------------------------

primary_truth = pit_study.primary_truth


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with its exact truth."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    cell = dataclasses.replace(CELLS[PRIMARY_CELL], n=n)
    return draw(cell, seed), {PRIMARY_ESTIMAND: primary_truth()}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """The risk difference of one full fit of :data:`PRIMARY_CELL` as a primary row."""
    cell = CELLS[PRIMARY_CELL]
    result = full_fit(cell, frame, seed)
    # The published study ID rounds the time. The fit uses the declared float.
    key = contrast_name("ate_regimen", "1", "0", None, cell.target_time)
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

wilson = pit_study.wilson


def gate(role: str, low: float, high: float) -> bool | None:
    """Whether a reading's Wilson interval passes the gate of its role; ``None`` without one."""
    if role == SIZE:
        return bool(high <= SIZE_CEILING)
    if role == POWER:
        return bool(low >= POWER_FLOOR)
    if role == CONTROL:
        return bool(low > SIZE_CEILING)
    return None


def rejects(p: float, cell: Cell, clock: str) -> bool:
    """Whether a reading counts as a rejection.

    A withheld test (``nan``) counts on the unfavourable side: a rejection in a size reading and
    in an ungated reading of a correct model, none in a power reading or a control.
    """
    if math.isnan(p):
        role = cell.role(clock)
        return role == SIZE or (role == READING and cell.null(clock))
    return p < LEVEL


def gated_readings() -> list[tuple[Cell, str, str]]:
    """``(cell, clock, role)`` of every gated reading."""
    return [(cell, clock, role) for cell in _CELLS for clock, role in cell.roles.items()]


def pass_probability(role: str, r: int, rate: float) -> float:
    """The chance that ``r`` fits pass the gate of ``role`` at a true rejection rate."""
    from scipy import stats

    k = np.arange(r + 1)
    low, high = wilson(k, r)
    passes = np.array([gate(role, a, b) for a, b in zip(low, high, strict=True)], dtype=bool)
    return float(stats.binom.pmf(k[passes], r, rate).sum())


def joint_pass_probability(rates: Mapping[tuple[str, str], float]) -> float:
    """The chance that every gate passes, the gates independent.

    Parameters
    ----------
    rates : Mapping
        ``{(cell, clock): rate}`` for every gated reading.
    """
    return math.prod(
        pass_probability(role, cell.replicates, rates[cell.name, clock])
        for cell, clock, role in gated_readings()
    )


def reading_verdict(cell: Cell, clock: str, k: int, r: int) -> dict[str, Any]:
    """One declared reading's count, rate, Wilson interval and verdict."""
    role = cell.role(clock)
    low, high = (float(value) for value in wilson(k, r))
    passed = gate(role, low, high)
    if passed is not None:
        verdict = "pass" if passed else "red"
    elif suspect(cell, clock) and low > SIZE_CEILING:
        verdict = "defect suspect"
    else:
        verdict = "reading"
    return {
        "cell": cell.name,
        "reading": clock,
        "role": role,
        "replicates": r,
        "rejections": k,
        "rate": k / r,
        "wilson_low": low,
        "wilson_high": high,
        "verdict": verdict,
    }


def width_faults(records: pd.DataFrame) -> list[str]:
    """The readings of a one-member cell with a fold model of another width, member or count.

    A cap may cite a cell only when this is empty. The default library chooses its member, so its
    cells have no declared width.
    """
    found = []
    for cell in _CELLS:
        rows = records.loc[records["group"] == cell.name]
        if rows.empty or cell.library == "default":
            continue
        for clock in cell.clocks:
            two = cell.paths or laws.LAWS[cell.law].competing
            expected = N_FOLDS * (2 if two and clock == "survival" else 1)
            fields = {
                "columns_min": cell.columns,
                "columns_max": cell.columns,
                "models": expected,
                f"{cell.library}_models": expected,
            }
            # A missing value equals nothing, so it is a fault.
            if not all(
                (rows[f"{clock}_{name}"].astype(float) == value).all()
                for name, value in fields.items()
            ):
                found.append(f"{cell.name}__{clock}")
    return found


def gate_verdicts(records: pd.DataFrame) -> pd.DataFrame:
    """Each declared reading's verdict, the columns that its models fitted, and the share of the
    fold models that hold the terms of each member of the default library."""
    out = []
    for cell in _CELLS:
        rows = records.loc[records["group"] == cell.name]
        if rows.empty:
            continue
        for clock in cell.clocks:
            p = rows[f"{clock}_p"].astype(float)
            k = sum(rejects(value, cell, clock) for value in p)
            out.append(
                reading_verdict(cell, clock, int(k), len(rows))
                | {
                    "withheld": int(p.isna().sum()),
                    "columns_min": int(rows[f"{clock}_columns_min"].min()),
                    "columns_max": int(rows[f"{clock}_columns_max"].max()),
                    **{
                        f"{terms}_share": float(
                            rows[f"{clock}_{terms}_models"].sum() / rows[f"{clock}_models"].sum()
                        )
                        for terms in TERMS
                    },
                }
            )
    return pd.DataFrame(out)


__all__ = [
    "BROKEN",
    "CELLS",
    "COMMITTED",
    "CONFIGURATION",
    "DECLARATION_PENDING",
    "FAMILY",
    "NEW",
    "PROPERTY_CELLS",
    "RECORD_COLUMNS",
    "ROWS",
    "STOP",
    "STREAMS",
    "STUDY",
    "Cell",
    "Support",
    "draw",
    "draw_and_fit",
    "draw_from_seed",
    "draw_scenario",
    "estimator",
    "final_outcome",
    "full_fit",
    "gate_verdicts",
    "joint_pass_probability",
    "key_record",
    "matches_the_full_fit",
    "nuisances",
    "outcome",
    "primary_truth",
    "reading_verdict",
    "rejects",
    "sample_seed",
    "suspect",
    "width_faults",
]
