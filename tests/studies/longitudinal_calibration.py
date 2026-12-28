r"""Evidence for the path calibration readings of the longitudinal families (``longitudinal-calibration``).

The subject is the pair of readings that :func:`cleverly.survival.diagnostics.censored_pit` and
:func:`cleverly.survival.diagnostics.local_calibration` print about a ``longitudinal`` or a
``continuous_longitudinal`` fit's own hazards (X131 Part C, plan-C rev 4, section 6, plans
repository). Each clock (the event, the censoring and, in continuous time, the visits) is read
along each unit's observed path: the global reading bins each path's censored PIT interval and
reads the bin masses with a Wald test on unit (or cluster) sums; the per-step reading regresses
each at-risk step's residual :math:`dN - \hat\lambda` on the unit's full observed history on one
half of the units and reads the other half's unit sums one-sided. The study validates the
readings, not any learner: the correct cells fit correctly specified nuisances, the power cells
deliberately wrong ones.

**Laws** (:mod:`tests.studies._longitudinal_calibration_laws`): ``LD`` (six nodes, a covariate
after baseline driving the event and the censoring), its variants ``LD-h``, ``LD-c``,
``LDq-h``, ``LDq-c`` at the sizes of :data:`EFFECTS`, ``LDe`` (an end-of-study outcome), ``LC``
(a cluster frailty), ``LT`` and ``LT1`` (a ``TimeToEvent`` grid, two causes or one) and ``CT``
(the registered continuous-time law with its visits stopped after
:data:`~tests.studies._longitudinal_calibration_laws.VISITS`), with its variants ``CT-d``,
``CT-c``, ``CT-v``, ``CTn-d`` and ``CTn-c``.

**The fits.** ``LTMLE`` (hazard model, one-step targeting, ten folds) with unpenalized main-terms
logistic learners, which contain each LD and LT law's node hazards and retention;
``SurvivalCTMLE`` (ten folds) with the same outcome learner on ``LT1``; and the nuisance fits of
``ContinuousLongitudinalTMLE`` (ten folds, ``CoxHazard("main")`` for every intensity, the last
target time 20). The continuous-time readings read only the cross-fitted initial intensities at
the largest visit cap (``record.clocks``), so the CT cells run the fit up to its nuisance fits
(``_Fit._cap_fits``) and read the clocks from them (:func:`ct_readings_fit`); the regime passes
that follow change nothing the readings read, which :func:`ct_standin_matches` checks against a
full fit. The wrong fits omit :math:`L` from the one nuisance their cell names
(:class:`~tests.studies._longitudinal_calibration_laws.OmitL`,
:class:`~tests.studies._longitudinal_calibration_laws.CoxWithout`).

**Oracle cells** read each draw's true hazards through the same at-risk rules and histories:
``LO1`` through :func:`cleverly.survival._path_calibration.array_clocks`, ``CO1`` from the true
continuous compensators at each unit's own times (the PIT interval degenerates to a point), and
``LC`` from LD's hazard given the unit's own history, which averages the shared frailty over its
posterior (plan-C review 3, finding 2), read with cluster sums and, as a contrast, unit sums.
``CO1`` builds its paths from the frame, so ``CO2`` runs the shipped clock pass
(``_Fit._clock_rows``) on the law's true intensities
(:class:`~tests.studies._longitudinal_calibration_laws.TrueIntensity` as every learner): the
fitted CT cells read conservative, so an anti-conservative error in the pass would hide there
(study design review, finding 4).

=========  ==============  ==============================================  =====  ===================
cell       law             readings                                        R      gate
=========  ==============  ==============================================  =====  ===================
LF1        LD              size, both readings, both clocks                3000   Wilson upper <= .075
LF2        LD-h            per-step survival power                         1000   Wilson lower >= .75
LF3        LD-c            per-step censoring power                        1000   as LF2
LF4h       LDq-h           global survival power                           1000   as LF2
LF4c       LDq-c           global censoring power                          1000   as LF2
LF5        LT              size, both readings, both clocks                3000   as LF1
LF6        LT1             size, survival clock (``SurvivalCTMLE``)        3000   as LF1
LF7        LDe             size, censoring clock (iterated mean)           3000   as LF1
LO1        LD (true)       size, both readings, both clocks                6000   as LF1
CF1        CT              size, both readings, three clocks               3000   as LF1
CF2-CF4    CT-d, -c, -v    per-step power of the clock the fit gets wrong  1000   as LF2
CF5d       CTn-d           global survival power, ``n = 4000``             1000   as LF2
CF5c       CTn-c           global censoring power, ``n = 8000``            1000   as LF2
CO1        CT (true)       size, both readings, three clocks               6000   as LF1
CO2        CT (true, fit)  size, both readings, three clocks               6000   as LF1
M1         LF1's fits      global survival at a regime's level             3000   Wilson lower >= .90
M2         CF1's fits      global visit with the gaps not reset            3000   as M1
M3L, M3C   LF1's, CF1's    per-step ``same_half``, every clock             3000   as M1
M4-*       LF2, LF3,       per-step at baseline history, and permuted      1000   Wilson upper <= .20
           CF2-CF4's fits
LC         LC (true)       size with cluster sums; unit sums beside it     6000   as LF1
L1LD, L1CT LD, CT          readings at ``n = 8000``                        500    reading
=========  ==============  ==============================================  =====  ===================

Every cell draws ``n = 2000`` but the L1 cells (``n = 8000``), CF5d (``n = 4000``) and CF5c
(``n = 8000``) (:data:`DRIFT_N`): the continuous-time fits read only the window up to the
clocks' end (Fix-21), where a proportional fit averages a coefficient whose shift changes sign
at the switch day,
so the global readings see the drift only at second order. On the windowed fits at
``n = 2000`` P0 read the censoring drift at 0.05 to 0.21 for every size from 1.5 to 3.0 and the
death drift at 0.77 at most; at ``n = 4000`` the death drift read 0.93 at 0.7, the censoring
drift 0.43 to 0.62, peaking near 1.5 to 2.0 and falling at 2.5 (a large switch censors the
high-:math:`L` units before the switch day, leaving less to miscalibrate after it), and at
``n = 8000`` the censoring drift read 0.98 at 1.5. The cells keep their gate and move ``n``
instead, so each claim is of its drift at its ``n``, published with P0's power curve beside it.
The oracle cells (LO1, CO1, CO2, LC) take 6,000 draws (:data:`ORACLE_REPLICATES`): on law CT
the oracle global survival reading is slightly liberal (CO1's P0 screen read 0.056, Wilson upper
0.065; pooled with CO2's 0.058), and at 3,000 the gated size readings would pass together with
about 0.89 only. Every fitted size cell takes 3,000 draws: at 1,000 a reading whose
true rate is 0.05 would pass its gate with probability 0.889 only (plan-C section 6 said 1,000;
the change is the study design's, made before any run). A reading a cell is not built for is recorded as a
descriptive rate beside it. A withheld reading counts as a rejection in a size or control
reading and on any correctly specified clock, and as a non-rejection in a power or mutation
reading, the unfavourable side of each.

**Red-cell readings** (declared before the run; plan-C section 6). An oracle cell above its gate
is a blocker for that statistic. A fitted size cell above its gate with its oracle green narrows
the rule to the compositions that passed. A power cell below its gate narrows that reading's rule
to the law families that passed, or leaves it descriptive. A mutation cell outside its gate is a
blocker until diagnosed. A red M4 narrows its power cell's claim to "detects a misfit", not "an
omitted history covariate"; it does not block. LC red is a blocker for clustered readings; LC's
unit-sum contrast at or below the size gate means clustering is not shown to matter on this law.
A recorded reading of a correctly specified clock (the other clocks of the power cells, every L1
reading) whose Wilson lower limit is above 0.075 is a defect suspect: it fails the summary and
blocks that clock's rule until diagnosed. At a true rate of at most 0.05 that has probability
below 0.001 at 500 keys and less at 1,000, so it does not move the family-wise pass
probability. LC's unit-sum readings and LF6's censoring readings are descriptive: the first is a
contrast P0 makes reject, the second reads a collaboratively selected censoring model that may
drop a covariate the outcome does not need (plan-C section 2.2). A continuous-time key whose
visit cap falls below :data:`~tests.studies._longitudinal_calibration_laws.VISITS` is read as it
is, and ``gates.csv`` counts such keys per cell. The CT stand-in fit
(:func:`ct_fit`) skips any refusal a full fit would raise after its nuisance fits; none applies
to these laws, which :func:`ct_standin_matches` checks per CT cell in P0. No threshold, count,
law, effect size, learner or seed moves after a verdict is seen.

**The primary phase** is a sanity row on fresh seeds: :data:`PRIMARY_REPLICATES` LF1-type fits of
law ``LD``, each reporting the risk at node six under ``always`` against its value from the law
(:data:`PRIMARY_TRUTH`). It shows the fits whose hazards the readings read are the correctly
specified fits they are declared to be.

**Seeds.** Each drawing cell has its own named stream (:data:`STREAMS`); P0 and smokes draw from
their own. A key's sample seed is a 64-bit value from :data:`SEED` (:func:`sample_seed`); the
fit's ``random_state`` is a separate 32-bit value (:func:`fit_seed`), and an oracle key's split
seed is derived from it as the shipped path derives a fit's.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._continuous_longitudinal_family import CONTINUOUS_LONGITUDINAL_FAMILY
from cleverly.longitudinal import LTMLE, LongitudinalData, SurvivalCTMLE
from cleverly.survival import ContinuousLongitudinalTMLE, _path_calibration
from cleverly.survival import diagnostics as survival_diagnostics
from cleverly.survival.cox import CoxHazard
from cleverly.survival.longitudinal import ContinuousLongitudinalData, _Fit
from tests.parallel import STUDY_JOBS
from tests.studies import _longitudinal_calibration_laws as laws
from tests.studies import survival_calibration_continuous as part_a
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

N: Final[int] = 2_000
N_FOLDS: Final[int] = 10
BINS: Final[int] = 10
LEVEL: Final[float] = survival_diagnostics.LOCAL_LEVEL
SEED: Final[int] = 2026120711
RESAMPLING_SEED: Final[int] = 2026120712
#: The continuous-time fits' target times: the clocks end at the last one.
CT_HORIZONS: Final[tuple[float, ...]] = (laws.CT_TIMES[-1],)
#: Units per cluster in ``LC``.
CLUSTER_SIZE: Final[int] = 10

#: The size of each power law's one moved value, fixed by P0 (plan-C section 6): the coefficient
#: of :math:`L` the wrong fit omits (``LD-h``, ``LD-c``; ``CT-d`` as a factor on the causes'
#: coefficients; ``CT-c``, ``CT-v``), the quadratic term the linear fit misses (``LDq-h``,
#: ``LDq-c``), ``CTn-d``'s and ``CTn-c``'s change of the coefficient of :math:`L` at the switch day, and ``LC``'s
#: frailty.
EFFECTS: Final[Mapping[str, float]] = {
    "LD-h": 0.4,
    "LD-c": -0.5,
    "LDq-h": 0.6,
    "LDq-c": -0.4,
    "CT-d": 1.0,
    "CT-c": 1.0,
    "CT-v": 0.4,
    "CTn-d": 0.7,
    "CTn-c": 1.5,
    "LC": 1.0,
}

#: Why a declared run is refused, or ``""`` once the pre-run decisions are made.
DECLARATION_PENDING: Final[str] = ""


def law_of(name: str, effects: Mapping[str, float] | None = None) -> Any:
    """The law of a name, with a power law's moved value at its :data:`EFFECTS` size (or at
    ``effects``'s, which P0 passes)."""
    e = {**EFFECTS, **(effects or {})}
    variants: dict[str, Any] = {
        "LD": laws.LD(),
        "LD-h": laws.LD(hazard_l=e["LD-h"]),
        "LD-c": laws.LD(retention_l=e["LD-c"]),
        "LDq-h": laws.LD(hazard_q=e["LDq-h"]),
        "LDq-c": laws.LD(retention_q=e["LDq-c"]),
        "LDe": laws.LD(end_of_study=True),
        "LC": laws.LD(frailty=e["LC"], cluster_size=CLUSTER_SIZE),
        "LT": laws.LT(),
        "LT1": laws.LT(causes=1),
        "CT": laws.CT(),
        "CT-d": laws.CT(death_scale=e["CT-d"]),
        "CT-c": laws.CT(censoring_l=e["CT-c"]),
        "CT-v": laws.CT(visit_l=e["CT-v"]),
        "CTn-d": laws.CT(drift=e["CTn-d"]),
        "CTn-c": laws.CT(drift_censoring=e["CTn-c"]),
    }
    return variants[name]


def is_ct(law: str) -> bool:
    """Whether ``law`` is of the continuous-time family."""
    return law.startswith("CT")


# ---- cells -------------------------------------------------------------------------------------

SIZE: Final = part_a.SIZE
POWER: Final = part_a.POWER
READING: Final = part_a.READING
#: An M4 reading: gated at the Wilson upper limit :data:`CONTROL_CEILING`.
CONTROL: Final = "control"
CLOCKS: Final[tuple[str, ...]] = ("survival", "censoring", "visit")
FORMS: Final[tuple[str, ...]] = ("global", "step")

#: The fit of a cell: ``ltmle``, ``ctmle`` (``SurvivalCTMLE``), ``iterated`` (iterated-mean
#: ``LTMLE``), ``ct`` (the continuous-time nuisance fits), ``ct_true`` (the same fit with the
#: law's true intensities as its learners) or ``oracle``.
FITS: Final[tuple[str, ...]] = ("ltmle", "ctmle", "iterated", "ct", "ct_true", "oracle")


@dataclass(frozen=True)
class Cell:
    """One declared cell.

    Parameters
    ----------
    name : str
        The cell id.
    law : str
        The law it draws (a source cell's law for a reading of another cell's fits).
    fit : str
        Its fit, one of :data:`FITS`.
    replicates : int
        Its declared draws.
    roles : Mapping
        ``{reading: role}``, a reading named ``"<clock>_<form>"`` for a cell's own readings and
        by the reading's record column for a derived cell; every reading the cell's fit gives
        and the mapping omits is recorded as :data:`READING`.
    wrong : str or None
        The nuisance the fit gets wrong: ``"survival"``, ``"censoring"`` or ``"visit"``.
    source : str or None
        The cell whose keys it reads, for M1 to M4; ``None`` when it draws its own.
    mutation : bool
        Whether its readings are deliberate-mutation controls.
    n : int
        The units of each draw.
    descriptive : tuple of str
        Clocks whose readings carry no verdict even when their model is correct (LF6's
        collaboratively selected censoring model, plan-C section 2.2).
    """

    name: str
    law: str
    fit: str
    replicates: int
    roles: Mapping[str, str]
    wrong: str | None = None
    source: str | None = None
    mutation: bool = False
    n: int = N
    descriptive: tuple[str, ...] = ()

    def clocks(self) -> tuple[str, ...]:
        """The clocks the cell's fit gives."""
        if self.source is not None:
            return ()
        if is_ct(self.law):
            return CLOCKS
        if self.fit == "iterated":
            return ("censoring",)
        return CLOCKS[:2]

    def readings(self) -> tuple[str, ...]:
        """Every reading the cell records: its own clocks' and its derived columns."""
        if self.source is not None:
            return tuple(self.roles)
        own = tuple(f"{clock}_{form}" for clock in self.clocks() for form in FORMS)
        return (*own, *(name for name in self.roles if name not in own))

    def role(self, reading: str) -> str:
        """The role of one reading."""
        return self.roles.get(reading, READING)

    def null(self, reading: str) -> bool:
        """Whether the reading's clock is correctly specified, so its rate is a size.

        LC's unit-sum readings are contrasts, never sizes: P0 picks the frailty so that they
        reject (study design review, finding 1).
        """
        if self.mutation or self.source is not None or reading.endswith("_unit"):
            return False
        clock = reading.split("_")[0]
        if clock in self.descriptive:
            return False
        if self.wrong == clock:
            return False
        if self.law in ("LDq-h", "CTn-d") and clock == "survival":
            return False
        return not (self.law in ("LDq-c", "CTn-c") and clock == "censoring")


#: Every fitted size cell's draws: at 1,000 a reading whose true rate is 0.05 passes its Wilson
#: gate with probability 0.889 only, and the 36 size readings would pass together with about
#: 0.1; at 3,000 each passes with 0.9999 at 0.05 (as in Parts A and B).
SIZE_REPLICATES: Final[int] = 3_000
#: The oracle cells' draws (LO1, CO1, CO2, LC): their readings sit at 0.055 to 0.058 in P0, where
#: 3,000 draws pass each gate with about 0.96 and the family with about 0.89; 6,000 tighten each
#: Wilson upper limit by a factor of about 0.7. The design check's option B, chosen before any
#: declared run.
ORACLE_REPLICATES: Final[int] = 6_000
POWER_REPLICATES: Final[int] = 1_000
LARGE_N: Final[int] = 8_000
#: ``n`` of the drift cells, whose global readings see a coefficient that changes sign inside
#: the window only at second order.
DRIFT_N: Final[Mapping[str, int]] = {"CF5d": 4_000, "CF5c": 8_000}
LARGE_REPLICATES: Final[int] = 500


def _size(*clocks: str) -> dict[str, str]:
    return {f"{clock}_{form}": SIZE for clock in clocks for form in FORMS}


def _m4(source: str) -> Cell:
    return Cell(
        f"M4-{source}",
        "",
        "derived",
        POWER_REPLICATES,
        {"m4_baseline_p": CONTROL, "m4_permuted_p": CONTROL},
        source=source,
    )


_CELLS: tuple[Cell, ...] = (
    Cell("LF1", "LD", "ltmle", SIZE_REPLICATES, _size("survival", "censoring")),
    Cell("LF2", "LD-h", "ltmle", POWER_REPLICATES, {"survival_step": POWER}, wrong="survival"),
    Cell("LF3", "LD-c", "ltmle", POWER_REPLICATES, {"censoring_step": POWER}, wrong="censoring"),
    Cell("LF4h", "LDq-h", "ltmle", POWER_REPLICATES, {"survival_global": POWER}),
    Cell("LF4c", "LDq-c", "ltmle", POWER_REPLICATES, {"censoring_global": POWER}),
    Cell("LF5", "LT", "ltmle", SIZE_REPLICATES, _size("survival", "censoring")),
    Cell("LF6", "LT1", "ctmle", SIZE_REPLICATES, _size("survival"), descriptive=("censoring",)),
    Cell("LF7", "LDe", "iterated", SIZE_REPLICATES, _size("censoring")),
    Cell("LO1", "LD", "oracle", ORACLE_REPLICATES, _size("survival", "censoring")),
    Cell("CF1", "CT", "ct", SIZE_REPLICATES, _size(*CLOCKS)),
    Cell("CF2", "CT-d", "ct", POWER_REPLICATES, {"survival_step": POWER}, wrong="survival"),
    Cell("CF3", "CT-c", "ct", POWER_REPLICATES, {"censoring_step": POWER}, wrong="censoring"),
    Cell("CF4", "CT-v", "ct", POWER_REPLICATES, {"visit_step": POWER}, wrong="visit"),
    Cell("CF5d", "CTn-d", "ct", POWER_REPLICATES, {"survival_global": POWER}, n=DRIFT_N["CF5d"]),
    Cell("CF5c", "CTn-c", "ct", POWER_REPLICATES, {"censoring_global": POWER}, n=DRIFT_N["CF5c"]),
    Cell("CO1", "CT", "oracle", ORACLE_REPLICATES, _size(*CLOCKS)),
    Cell("CO2", "CT", "ct_true", ORACLE_REPLICATES, _size(*CLOCKS)),
    Cell("M1", "", "derived", SIZE_REPLICATES, {"m1_p": POWER}, source="LF1", mutation=True),
    Cell("M2", "", "derived", SIZE_REPLICATES, {"m2_p": POWER}, source="CF1", mutation=True),
    Cell(
        "M3L",
        "",
        "derived",
        SIZE_REPLICATES,
        {f"m3_{clock}_p": POWER for clock in CLOCKS[:2]},
        source="LF1",
        mutation=True,
    ),
    Cell(
        "M3C",
        "",
        "derived",
        SIZE_REPLICATES,
        {f"m3_{clock}_p": POWER for clock in CLOCKS},
        source="CF1",
        mutation=True,
    ),
    _m4("LF2"),
    _m4("LF3"),
    _m4("CF2"),
    _m4("CF3"),
    _m4("CF4"),
    Cell(
        "LC",
        "LC",
        "oracle",
        ORACLE_REPLICATES,
        {
            "survival_global": SIZE,
            "survival_step": SIZE,
            "survival_global_unit": READING,
            "survival_step_unit": READING,
        },
    ),
    Cell("L1LD", "LD", "ltmle", LARGE_REPLICATES, {}, n=LARGE_N),
    Cell("L1CT", "CT", "ct", LARGE_REPLICATES, {}, n=LARGE_N),
)
CELLS: Final[Mapping[str, Cell]] = {cell.name: cell for cell in _CELLS}
#: The derived cells, by the cell whose keys they read.
DERIVED: Final[Mapping[str, tuple[str, ...]]] = {
    source: tuple(c.name for c in _CELLS if c.source == source)
    for source in sorted({c.source for c in _CELLS if c.source is not None})
}

#: The gates: a size rate's 95% Wilson upper limit at most :data:`SIZE_CEILING`, a power
#: rate's lower limit at least :data:`POWER_FLOOR`, a mutation's at least
#: :data:`MUTATION_FLOOR`, an M4 control's upper limit at most :data:`CONTROL_CEILING`.
SIZE_CEILING: Final[float] = part_a.SIZE_CEILING
POWER_FLOOR: Final[float] = part_a.POWER_FLOOR
MUTATION_FLOOR: Final[float] = part_a.MUTATION_FLOOR
CONTROL_CEILING: Final[float] = 0.20

FAMILY: Final[str] = "path_calibration"
PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(
        f"{cell.name}__{reading}" for cell in CELLS.values() for reading in cell.readings()
    )
}


def drawing_cells() -> tuple[Cell, ...]:
    """The cells that draw keys of their own."""
    return tuple(cell for cell in CELLS.values() if cell.source is None)


def fits() -> int:
    """The declared run's fits (the oracle and derived cells fit nothing of their own)."""
    return sum(cell.replicates for cell in drawing_cells() if cell.fit != "oracle")


# ---- seeds -------------------------------------------------------------------------------------

STREAMS: Final[Mapping[str, str]] = {cell.name: f"x131c-{cell.name}" for cell in drawing_cells()}
PILOT_STREAM: Final[str] = "x131c-p0"
SMOKE_STREAM: Final[str] = "x131c-smoke"

PRIMARY_SCENARIO: Final[str] = "LD"
PRIMARY_ESTIMAND: Final[str] = f"risk_regimen[always @ t={laws.K}]"
PRIMARY_REPLICATES: Final[int] = 1_000
PRIMARY_N: Final[int] = N
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {PRIMARY_SCENARIO: (PRIMARY_ESTIMAND,)}
SUBJECT: Final[str] = "cleverly-path-calibration"
GATES_ARTIFACT: Final[str] = "gates.csv"

STUDY = StudyRecord(
    name="path calibration of longitudinal hazards",
    slug="longitudinal-calibration",
    artifacts=ROOT / "tests" / "canonical" / "longitudinal_calibration",
    document="docs/technical-reference/method-evidence/longitudinal-calibration.md",
    anchor="path-calibration-of-longitudinal-hazards",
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
        "tests/studies/longitudinal_calibration.py",
        "tests/studies/longitudinal_calibration_properties.py",
        "tests/studies/_longitudinal_calibration_laws.py",
        "tests/studies/continuous_time_longitudinal_law.py",
        "tests/studies/survival_calibration_continuous.py",
        "tests/studies/_survival_calibration_laws.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.longitudinal_calibration",
    properties_module="tests.studies.longitudinal_calibration_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_ARTIFACT,),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "folds": N_FOLDS,
    "learners": "LTMLE and SurvivalCTMLE: unpenalized main-terms logistic regression for every "
    "hazard, retention and treatment model (LinearRegression pseudo-outcomes); "
    'ContinuousLongitudinalTMLE: CoxHazard("main") for every intensity',
    "wrong_learners": "OmitL (the LD design without L) and CoxWithout (the CT window without L) "
    "on the one nuisance the cell names",
    "regressor": "local_calibration's default_regressor, seeded as the shipped path seeds it",
    "bins": BINS,
    "level": LEVEL,
    "ct_horizons": CT_HORIZONS,
    "ct_fit": "the nuisance fits only (_Fit._cap_fits) and the clock pass (_Fit._clock_rows)",
    "effects": dict(EFFECTS),
    "cluster_size": CLUSTER_SIZE,
    "cells": {
        name: {
            "law": cell.law,
            "fit": cell.fit,
            "replicates": cell.replicates,
            "roles": dict(cell.roles),
            "wrong": cell.wrong,
            "source": cell.source,
            "n": cell.n,
        }
        for name, cell in CELLS.items()
    },
    "size_gate": f"95% Wilson upper limit <= {SIZE_CEILING}",
    "power_gate": f"95% Wilson lower limit >= {POWER_FLOOR}",
    "mutation_gate": f"95% Wilson lower limit >= {MUTATION_FLOOR}",
    "control_gate": f"95% Wilson upper limit <= {CONTROL_CEILING}",
    "withheld": "a rejection in a size or control reading and on a correctly specified clock, "
    "none in a power or mutation reading",
    "primary": f"sanity row: {PRIMARY_REPLICATES} LF1-type fits of law LD, {PRIMARY_ESTIMAND}",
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
    """The fit's ``random_state`` for one key, and an oracle key's split root."""
    return stream_seed(STUDY, "fit", stream, group, index)


# ---- draws -------------------------------------------------------------------------------------


def draw(law: str, n: int, seed: int, effects: Mapping[str, float] | None = None) -> Any:
    """One draw of ``law``: an LD or LT :class:`~laws.Draw`, or a CT :class:`~laws.CTDraw`."""
    spec = law_of(law, effects)
    if is_ct(law):
        return laws.draw_ct(spec, n, seed)
    if law.startswith("LT"):
        return laws.draw_lt(spec, n, seed)
    return laws.draw_ld(spec, n, seed)


# ---- the fits ----------------------------------------------------------------------------------


def logistic() -> LogisticRegression:
    """The correctly specified node learner: an unpenalized main-terms logistic regression."""
    return LogisticRegression(C=np.inf, max_iter=2000)


def ltmle(cell: Cell, seed: int) -> LTMLE:
    """The cell's ``LTMLE`` (or ``SurvivalCTMLE``), its wrong nuisance without :math:`L`."""
    if cell.fit == "ctmle":
        return SurvivalCTMLE(
            {"never": 0, "always": 1},
            reference="never",
            horizons=[laws.K],
            outcome_learner=logistic(),
            n_folds=N_FOLDS,
            random_state=seed,
        )
    settings: dict[str, Any] = {
        "survival_model": "hazard",
        "targeting": "one_step",
        "outcome_learner": logistic(),
        "treatment_learner": logistic(),
        "censoring_learner": logistic(),
        "n_folds": N_FOLDS,
        "random_state": seed,
    }
    if not cell.law.startswith("LT"):
        settings["pseudo_learner"] = LinearRegression()
    if cell.wrong == "survival":
        settings["outcome_learner"] = laws.OmitL(logistic())
    if cell.wrong == "censoring":
        settings["censoring_learner"] = laws.OmitL(logistic())
    if cell.fit == "iterated":
        settings.update(
            survival_model="iterated_mean",
            targeting="iterative",
            outcome_learner=LinearRegression(),
        )
    return LTMLE({"never": 0, "always": 1}, **settings)


def fit_ltmle(cell: Cell, drawn: laws.Draw, seed: int) -> Any:
    """Fit one LD or LT draw."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator = ltmle(cell, seed)
        if cell.law.startswith("LT"):
            return estimator.fit(LongitudinalData.from_time_to_event(drawn.frame, **drawn.columns))
        return estimator.fit(drawn.frame, **drawn.columns)


def ct_estimator(cell: Cell, seed: int) -> ContinuousLongitudinalTMLE:
    """The cell's continuous-time estimator, its wrong intensity without :math:`L`."""
    library = {
        "survival": "hazard_library",
        "censoring": "censoring_library",
        "visit": "visit_library",
    }
    settings: dict[str, Any] = {name: [CoxHazard("main")] for name in library.values()}
    if cell.wrong is not None:
        settings[library[cell.wrong]] = [laws.CoxWithout()]
    if cell.fit == "ct_true":
        settings = {
            "hazard_library": [laws.TrueIntensity("death")],
            "censoring_library": [laws.TrueIntensity("censoring")],
            "visit_library": [laws.TrueIntensity("visit")],
        }
    return ContinuousLongitudinalTMLE(
        list(CT_HORIZONS),
        regimens={"always": 1, "never": 0},
        reference="never",
        cross_fit=True,
        n_folds=N_FOLDS,
        random_state=seed,
        **settings,
    )


def ct_data(estimator: ContinuousLongitudinalTMLE, frame: pd.DataFrame) -> Any:
    """The container a CT fit of ``frame`` builds."""
    return ContinuousLongitudinalData.from_frame(frame, causes=estimator.causes, **laws.CT_COLUMNS)


def _standin(
    data: Any,
    estimator: Any,
    clocks: Any,
    caps: tuple[int, ...],
    cross_fit: bool,
    records: dict[str, Any],
) -> Any:
    """A result-shaped object that the shipped readings read as they read a continuous-time
    fit: its data, its estimator's seed, its clock rows, its caps and its models' columns."""
    return SimpleNamespace(
        assessment_family=CONTINUOUS_LONGITUDINAL_FAMILY,
        data=data,
        n=int(data.n),
        horizons=tuple(CT_HORIZONS),
        estimator=estimator,
        record=SimpleNamespace(
            clocks=clocks,
            caps=caps,
            cross_fitted=cross_fit,
            hazard_columns=records["hazard_columns"],
            censoring_columns=records["censoring_columns"],
        ),
    )


def ct_fit(cell: Cell, frame: pd.DataFrame, seed: int) -> Any:
    """The continuous-time fit's nuisance fits and clock pass, as a result-shaped object.

    The clocks read only the cross-fitted initial intensities at the largest cap
    (``record.clocks``), fixed before the regime passes, which draw nothing they use.
    """
    estimator = ct_estimator(cell, seed)
    data = ct_data(estimator, frame)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = _Fit(estimator, data)
        cap_fits = fit._cap_fits()
        largest = cap_fits[max(fit.caps)]
        rows = fit._clock_rows(largest)
    return _standin(data, estimator, rows, tuple(fit.caps), estimator.cross_fit, largest.records)


def ct_standin_matches(frame: pd.DataFrame, seed: int, cell_name: str = "CF1") -> bool:
    """Whether :func:`ct_fit`'s readings equal a full fit's on one draw of a CT cell's fit."""
    cell = CELLS[cell_name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = ct_estimator(cell, seed).fit(frame, **laws.CT_COLUMNS)
    short = ct_fit(cell, frame, seed)
    a, b = survival_diagnostics.censored_pit(full), survival_diagnostics.censored_pit(short)
    la = survival_diagnostics.local_calibration(full)
    lb = survival_diagnostics.local_calibration(short)
    return all(a[k] == b[k] for k in a) and all(
        (la[k].p_value, la[k].statistic, la[k].n_test)
        == (lb[k].p_value, lb[k].statistic, lb[k].n_test)
        for k in la
    )


# ---- the oracles -------------------------------------------------------------------------------


def _oracle_result(data: Any, root: int) -> Any:
    """A result-shaped object for an oracle's readings: cross-fitted, seeded by ``root``."""
    return SimpleNamespace(
        data=data,
        n=int(data.n),
        estimator=SimpleNamespace(random_state=int(root)),
        record=SimpleNamespace(cross_fitted=True),
        assessment_family="longitudinal",
    )


def ld_oracle_clocks(drawn: laws.Draw, *, clustered: bool = True) -> tuple[Any, dict[str, Any]]:
    """The data and the true clocks of an LD draw (``clustered=False`` drops ``id=``)."""
    columns = dict(drawn.columns)
    if not clustered:
        columns.pop("id", None)
    data = LongitudinalData.from_frame(drawn.frame, **columns)
    modelled = np.ones(int(data.n_times), dtype=bool)
    return data, _path_calibration.array_clocks(data, drawn.hazards, drawn.retention, modelled)


def ct_oracle_clocks(drawn: laws.CTDraw) -> tuple[Any, dict[str, Any]]:
    """The data and the true clocks of a CT draw, from the true compensators.

    Each frame row is one segment: the death and censoring clocks run over
    ``(start, min(stop, 20)]`` and the visit clock over each gap before the
    :data:`~laws.VISITS`-th visit. A path's ``before`` and ``through`` are both
    :math:`\\exp(-\\Lambda)` at the path's own exit, so its PIT interval is a point; a step's
    residual is :math:`dN - \\Delta\\Lambda` over its segment.
    """
    frame = drawn.frame
    data = ct_data(ct_estimator(CELLS["CF1"], 0), frame)
    if not (
        np.array_equal(np.asarray(data.visit_time, dtype=float), frame["start"].to_numpy())
        and int(data.n) == frame["id"].nunique()
    ):
        raise AssertionError("the CT container's visits do not follow the frame's rows")
    last = float(CT_HORIZONS[-1])
    start = frame["start"].to_numpy(dtype=float)
    stop = frame["stop"].to_numpy(dtype=float)
    code = frame["event"].to_numpy(dtype=int)
    unit = np.asarray(data.unit, dtype=int)
    k = np.asarray(data.visit_index, dtype=int)
    final = np.r_[unit[1:] != unit[:-1], True]
    rows = np.flatnonzero(start < last)
    end = np.minimum(stop, last)
    ended = stop <= last
    coded = np.asarray(frame["A"].to_numpy(), dtype=int)
    weight = np.ones(int(data.n))
    out: dict[str, Any] = {}
    for clock, rate, fires, keep in (
        ("survival", "rate_death", final & (code > 0) & ended, rows),
        ("censoring", "rate_censoring", final & (code == 0) & ended, rows),
        ("visit", "rate_visit", ~final & ended, rows[k[rows] < laws.VISITS]),
    ):
        lam = laws.ct_compensator(frame.iloc[keep], rate, start[keep], end[keep])
        residual = fires[keep].astype(float) - lam
        if clock == "visit":
            path_unit, total, fired = unit[keep], lam, fires[keep]
        else:
            path_unit = np.arange(int(data.n))
            total = np.zeros(int(data.n))
            np.add.at(total, unit[keep], lam)
            fired = np.zeros(int(data.n), dtype=bool)
            np.logical_or.at(fired, unit[keep], fires[keep])
        history, names, measured = _path_calibration._visit_history(data, coded, keep, laws.VISITS)
        survived = np.exp(-total)
        out[clock] = _path_calibration.Clock(
            name=clock,
            before=survived,
            through=survived,
            fired=fired,
            group=path_unit,
            weight=weight[path_unit],
            residual=residual,
            history=history,
            history_names=names,
            history_step=measured,
            step_group=unit[keep],
            step_weight=weight[unit[keep]],
            last_step=last,
        )
    return data, out


# ---- the mutations -----------------------------------------------------------------------------


def regime_level_survival(result: Any) -> Any:
    """M1: the survival clock read at the ``never`` level of the stored hazards for every unit,
    instead of each unit's own observed level."""
    initial = result.initial_hazards
    if initial.observed is not None:
        raise AssertionError("M1 reads a held baseline treatment's stored levels")
    never = np.clip(np.asarray(initial.hazards, dtype=float)[:, :, 0, :].sum(axis=2), 0.0, 1.0)
    modelled = np.zeros(int(result.data.n_times), dtype=bool)
    return _path_calibration.array_clocks(result.data, never, None, modelled)["survival"]


def visit_not_reset(clock: Any) -> Any:
    """M2: the visit clock with each gap's product carried over from the unit's earlier gaps,
    as if the gaps were not reset at a visit."""
    if clock.residual.size != clock.before.size:
        raise AssertionError("the visit clock holds one step row per gap, in the gaps' order")
    order = np.lexsort((clock.history[:, 0], clock.group))
    through = clock.through[order]
    group = clock.group[order]
    carried = np.ones(order.size)
    for i in range(1, order.size):
        if group[i] == group[i - 1]:
            carried[i] = carried[i - 1] * through[i - 1]
    factor = np.empty(order.size)
    factor[order] = carried
    return dataclasses.replace(clock, before=clock.before * factor, through=clock.through * factor)


#: The baseline columns M4's restricted regressor keeps: the step, its time, the baseline
#: covariates and the baseline treatment, without :math:`L` at any step.
BASELINE_HISTORY: Final[frozenset[str]] = frozenset({"step", "time", "W", "W1", "W2", "A_1", "A@0"})


def baseline_history(clock: Any) -> Any:
    """M4: the per-step regressor's history restricted to :data:`BASELINE_HISTORY`."""
    keep = [j for j, name in enumerate(clock.history_names) if name in BASELINE_HISTORY]
    return dataclasses.replace(
        clock,
        history=clock.history[:, keep],
        history_names=tuple(clock.history_names[j] for j in keep),
        history_step=np.asarray(clock.history_step)[keep],
    )


# ---- the readings ------------------------------------------------------------------------------


def _p(value: float | None) -> float:
    return math.nan if value is None else float(value)


def read_clocks(result: Any, clocks: Mapping[str, Any]) -> dict[str, float]:
    """Both readings of each clock, through the shipped report path's bodies."""
    out: dict[str, float] = {}
    for name, clock in clocks.items():
        pit = survival_diagnostics._path_pit(result, name, clock, BINS)
        local = survival_diagnostics._path_local(result, name, clock, None, None)
        out[f"{name}_global"] = _p(pit.p_value)
        out[f"{name}_step"] = _p(local.p_value)
        if not isinstance(clock, str):
            out[f"{name}_paths"] = float(clock.before.size)
            out[f"{name}_fired"] = float(np.mean(clock.fired))
    return out


def derived_readings(cell: Cell, result: Any, clocks: Mapping[str, Any]) -> dict[str, float]:
    """The readings of the derived cells that read this cell's keys."""
    out: dict[str, float] = {}
    for name in DERIVED.get(cell.name, ()):
        if name == "M1":
            mutated = regime_level_survival(result)
            out["m1_p"] = _p(
                survival_diagnostics._path_pit(result, "survival", mutated, BINS).p_value
            )
        elif name == "M2":
            mutated = visit_not_reset(clocks["visit"])
            out["m2_p"] = _p(survival_diagnostics._path_pit(result, "visit", mutated, BINS).p_value)
        elif name.startswith("M3"):
            for clock in clocks:
                reading = survival_diagnostics._path_local(
                    result, clock, clocks[clock], None, None, _mutation="same_half"
                )
                out[f"m3_{clock}_p"] = _p(reading.p_value)
        else:
            clock = cell.wrong or "survival"
            restricted = baseline_history(clocks[clock])
            base = survival_diagnostics._path_local(result, clock, restricted, None, None)
            permuted = survival_diagnostics._path_local(
                result, clock, clocks[clock], None, None, _mutation="permute_x"
            )
            out["m4_baseline_p"] = _p(base.p_value)
            out["m4_permuted_p"] = _p(permuted.p_value)
    return out


def read_key(cell: Cell, drawn: Any, seed: int) -> dict[str, float]:
    """Every reading of one key of a drawing cell."""
    if cell.fit == "oracle":
        if is_ct(cell.law):
            data, clocks = ct_oracle_clocks(drawn)
            return read_clocks(_oracle_result(data, seed), clocks)
        data, clocks = ld_oracle_clocks(drawn)
        out = read_clocks(_oracle_result(data, seed), clocks)
        if cell.law == "LC":
            data, unit_clocks = ld_oracle_clocks(drawn, clustered=False)
            unit = read_clocks(_oracle_result(data, seed), unit_clocks)
            out.update({f"{key}_unit": value for key, value in unit.items()})
        return out
    if cell.fit in ("ct", "ct_true"):
        result = ct_fit(cell, drawn.frame, seed)
        clocks = _path_calibration.continuous_longitudinal_clocks(result)
        out = read_clocks(result, clocks)
        out["cap"] = float(result.record.clocks.cap)
    else:
        result = fit_ltmle(cell, drawn, seed)
        clocks = survival_diagnostics._path_clocks(result)
        out = read_clocks(result, clocks)
    out.update(derived_readings(cell, result, clocks))
    return out


def key_record(
    cell_name: str,
    index: int,
    stream: str | None = None,
    *,
    group: str | None = None,
    effects: Mapping[str, float] | None = None,
    drawn: Any = None,
) -> dict[str, Any]:
    """The record of one key of a drawing cell: draw, fit or read the truth, read every clock.

    P0 names its own ``group`` (the cell at one candidate size) and passes the candidate's
    ``effects``; the declared run passes neither.
    """
    cell = CELLS[cell_name]
    if cell.source is not None:
        raise ValueError(f"{cell_name} reads {cell.source}'s keys and draws none")
    stream = STREAMS[cell_name] if stream is None else stream
    group = cell_name if group is None else group
    row: dict[str, Any] = {
        "group": group,
        "cell": cell_name,
        "law": cell.law,
        "replicate": index,
        "stream": stream,
        "n": cell.n,
        "sample_seed": sample_seed(stream, group, index),
        "fit_seed": fit_seed(stream, group, index),
    }
    start = time.perf_counter()
    if drawn is None:
        drawn = draw(cell.law, cell.n, int(row["sample_seed"]), effects)
    row.update(read_key(cell, drawn, int(row["fit_seed"])))
    row["seconds"] = time.perf_counter() - start
    return {name: row.get(name, math.nan) for name in RECORD_COLUMNS}


def key_draw(cell_name: str, index: int, stream: str) -> Any:
    """The sample of one declared key, drawn outside the fit (the property runner's draw)."""
    cell = CELLS[cell_name]
    return draw(cell.law, cell.n, sample_seed(stream, cell_name, index))


#: The per-key record: the key, each clock's two p-values, its paths and the share fired, LC's
#: unit-sum contrast, the derived cells' p-values, CT's visit cap and the key's seconds.
RECORD_COLUMNS: Final[tuple[str, ...]] = (
    "group",
    "cell",
    "law",
    "replicate",
    "stream",
    "n",
    "sample_seed",
    "fit_seed",
    "seconds",
    "cap",
    *(
        f"{clock}_{field}{suffix}"
        for suffix in ("", "_unit")
        for clock in CLOCKS
        for field in ("global", "step", "paths", "fired")
    ),
    "m1_p",
    "m2_p",
    *(f"m3_{clock}_p" for clock in CLOCKS),
    "m4_baseline_p",
    "m4_permuted_p",
)


# ---- the primary phase --------------------------------------------------------------------------

#: The risk at node six of law LD under ``always``, from the law with no censoring:
#: :func:`ld_risk` at ``10**8`` units with seed 0, Monte Carlo SE 2.1e-5, which the design test
#: recomputes at ``2 * 10**6`` units. (The risk difference is about 0.001, the treatment's direct
#: effect and its effect through :math:`L` nearly cancelling, so a sanity row on it could not
#: show a sign error.)
PRIMARY_TRUTH: Final[float] = 0.5988239500092568


def ld_risk(treated: int, units: int, seed: int, chunk: int = 2_000_000) -> tuple[float, float]:
    """The risk at node six of law LD under ``A = treated`` with no censoring, by simulation,
    and its Monte Carlo SE."""
    rng = np.random.default_rng(seed)
    law = laws.LD()
    total = squares = 0.0
    done = 0
    while done < units:
        m = min(chunk, units - done)
        W = rng.normal(size=m)
        A = np.full(m, float(treated))
        L = 0.5 * W + rng.normal(size=m)
        survive = np.ones(m)
        for k in range(1, laws.K + 1):
            if k > 1:
                L = 0.6 * L + 0.4 * A + rng.normal(size=m)
            survive *= 1.0 - law.hazard(L, A, W, np.zeros(m))
        risk = 1.0 - survive
        total += float(risk.sum())
        squares += float((risk**2).sum())
        done += m
    mean = total / units
    return mean, math.sqrt(max(squares / units - mean**2, 0.0) / units)


def primary_truth() -> float:
    """The risk of the primary row (:data:`PRIMARY_TRUTH`)."""
    return PRIMARY_TRUTH


def primary_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """The risk under ``always`` of one LF1-type fit of law LD as a primary row."""
    drawn = laws.Draw(
        frame, np.zeros((0, laws.K)), np.zeros((0, laws.K)), laws.ld_columns(laws.LD())
    )
    result = fit_ltmle(CELLS["LF1"], drawn, seed)
    estimate = result[PRIMARY_ESTIMAND]
    low, high = (float(value) for value in estimate.ci)
    reference = float(truth_map[PRIMARY_ESTIMAND])
    return [
        {
            "implementation": SUBJECT,
            "scenario": scenario,
            "replicate": replicate,
            "n": int(result.data.n),
            "estimand": PRIMARY_ESTIMAND,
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


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with its truth."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return laws.draw_ld(laws.LD(), n, seed).frame, {PRIMARY_ESTIMAND: primary_truth()}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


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

wilson = part_a.wilson
size_pass_probability = part_a.size_pass_probability
power_pass_probability = part_a.power_pass_probability


def control_pass_probability(r: int, rate: float) -> float:
    """``P(Wilson upper <= CONTROL_CEILING)`` at a true rate, exact binomial."""
    from scipy import stats

    k = np.arange(r + 1)
    ok = wilson(k, r)[1] <= CONTROL_CEILING
    return float(stats.binom.pmf(k[ok], r, rate).sum())


def rejects(p: float, role: str, null: bool = False) -> bool:
    """Whether a reading counts as a rejection; a withheld reading (``nan``) counts on the
    unfavourable side: a rejection in a size or control reading and on a correctly specified
    clock, none in a power or mutation reading."""
    if math.isnan(p):
        return role in (SIZE, CONTROL) or null
    return p < LEVEL


def gated_readings() -> list[tuple[str, str, str]]:
    """``(cell, reading, role)`` of every gated reading."""
    return [
        (cell.name, reading, cell.role(reading))
        for cell in CELLS.values()
        for reading in cell.readings()
        if cell.role(reading) in (SIZE, POWER, CONTROL)
    ]


def family_pass_probability(
    size: float, power: float, mutation: float = 0.999, control: float = 0.05
) -> float:
    """The chance that every gate passes, the gates independent, at common true rates."""
    total = 1.0
    for name, _reading, role in gated_readings():
        cell = CELLS[name]
        r = CELLS[cell.source].replicates if cell.source is not None else cell.replicates
        if role == CONTROL:
            total *= control_pass_probability(r, control)
        elif cell.mutation:
            total *= power_pass_probability(r, mutation, MUTATION_FLOOR)
        elif role == SIZE:
            total *= size_pass_probability(r, size)
        else:
            total *= power_pass_probability(r, power)
    return total


def reading_verdict(cell: Cell, reading: str, k: int, r: int, withheld: int = 0) -> dict[str, Any]:
    """One declared reading's count, rate, Wilson interval and verdict."""
    role = cell.role(reading)
    low, high = (float(v) for v in wilson(k, r))
    if role == SIZE:
        verdict = "pass" if high <= SIZE_CEILING else "red"
    elif role == CONTROL:
        verdict = "pass" if high <= CONTROL_CEILING else "red"
    elif role == POWER:
        floor = MUTATION_FLOOR if cell.mutation else POWER_FLOOR
        verdict = "pass" if low >= floor else "red"
    elif cell.null(reading) and low > SIZE_CEILING:
        verdict = "defect suspect"
    else:
        verdict = "reading"
    return {
        "cell": cell.name,
        "reading": reading,
        "role": role,
        "replicates": r,
        "rejections": k,
        "withheld": withheld,
        "rate": k / r,
        "wilson_low": low,
        "wilson_high": high,
        "verdict": verdict,
    }


def gate_verdicts(records: pd.DataFrame) -> pd.DataFrame:
    """Each declared reading's count, rate, Wilson interval and verdict from the run's records
    (one per key; a derived cell reads its source's)."""
    out = []
    for cell in CELLS.values():
        rows = records.loc[records["group"] == (cell.source or cell.name)]
        r = len(rows)
        if r == 0:
            continue
        for reading in cell.readings():
            if reading not in rows:
                continue
            role, null = cell.role(reading), cell.null(reading)
            values = rows[reading].astype(float).tolist()
            k = int(sum(rejects(p, role, null) for p in values))
            withheld = int(sum(math.isnan(p) for p in values))
            out.append(reading_verdict(cell, reading, k, r, withheld))
        if is_ct(cell.law) and cell.source is None and cell.fit != "oracle" and "cap" in rows:
            # Keys whose visit cap fell below the law's visits are read as they are; their count
            # is reported (study design review, finding 6).
            short = int((rows["cap"].astype(float) < laws.VISITS).sum())
            out.append(
                {
                    "cell": cell.name,
                    "reading": "cap_below_visits",
                    "role": READING,
                    "replicates": r,
                    "rejections": short,
                    "withheld": 0,
                    "rate": short / r,
                    "wilson_low": math.nan,
                    "wilson_high": math.nan,
                    "verdict": "reading",
                }
            )
    return pd.DataFrame(out)


#: The committed P0 summary (:mod:`tests.studies.longitudinal_calibration_pilot`).
P0_SUMMARY: Final[Path] = Path(__file__).with_name("longitudinal_calibration_p0.json")

__all__ = [
    "CELLS",
    "CONFIGURATION",
    "DECLARATION_PENDING",
    "EFFECTS",
    "FAMILY",
    "PROPERTY_CELLS",
    "RECORD_COLUMNS",
    "STREAMS",
    "STUDY",
    "Cell",
    "ct_fit",
    "ct_oracle_clocks",
    "ct_standin_matches",
    "draw",
    "draw_and_fit",
    "draw_from_seed",
    "draw_scenario",
    "family_pass_probability",
    "fit_ltmle",
    "gate_verdicts",
    "key_draw",
    "key_record",
    "law_of",
    "ld_oracle_clocks",
    "ld_risk",
    "primary_truth",
    "read_key",
    "reading_verdict",
    "rejects",
    "sample_seed",
]
