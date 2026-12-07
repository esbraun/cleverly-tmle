r"""Evidence for the local calibration test of continuous-time survival fits (``survival-calibration-local``).

The subject is a test that :func:`cleverly.survival.diagnostics.local_calibration` prints about
a fit's own nuisance curves (X131 Part B, plan-B rev 4, section 5, plans repository). Each
row's censored PIT contribution (:func:`cleverly.survival._pit.contributions`) has mean
``1/B`` in every bin given the row's received arm and baseline covariates when the curve is
the true one. The test splits the rows in half, regresses each bin's mass on ``X = (arm, L)``
on one half with the default regressor, and studentizes the held-out mean of
``(c_i - w)^T (r(X_i) - w)``, one-sided (:func:`cleverly.survival._pit.split_test`). The study
validates the test, not any learner: the correct arms fit correctly specified main-terms Cox
hazards as known-correct nuisances, the wrong arms deliberately wrong ones.

**Laws** (:mod:`tests.studies._survival_calibration_laws`). Part A's ``C``, ``Cc``, ``Ch``,
``INT``, ``INTc``, ``NPH`` and ``CW``, and Part B's interaction laws: ``INT55`` and ``INT55c``
(the event's omitted ``gamma L1 L2``) and ``CINT`` and ``CINTc`` (the censoring's), each at the
interaction size of :data:`GAMMA`, which pilot P0 fixes
(:mod:`tests.studies.survival_calibration_local_pilot`).

**The fit** is Part A's (:func:`tests.studies.survival_calibration_continuous.estimator`):
ten-fold cross-fitted ``ContinuousSurvivalTMLE`` with ``CoxHazard("main")`` hazards and a
main-terms logistic treatment model at ``n = 2000``, the target time the law's 80th
percentile of the observed time (:data:`TARGET_TIME`). Each fit is read by both runs through
the shipped report path (``diagnostics._local_reading``, the body of ``local_calibration``)
with the default regressor, and by Part A's global test on the same curves.

**Oracle cells** read each draw's true curves, cut at its last observed time at or before
``t80``, through :func:`cleverly.survival._pit.local_reading` with the default regressor
seeded as the shipped path seeds it, so they measure the statistic's own size, which a
conservative fit could mask.

=======  ================  ========================================  =====  =====================
cell     law               readings                                  R      gate
=======  ================  ========================================  =====  =====================
F1-F3    C, Cc, Ch         size, both runs; either                   3000   Wilson upper <= 0.075
O1-O3    C, Cc, Ch (true)  same                                      3000   same
D1, D2   INT55, INT55c     power survival; size censoring            1000   Wilson lower >= 0.75
D3, D4   CINT, CINTc       power censoring; size survival            1000   as D1
D5, D5c  INT, INTc         both runs (survival: the saturated signal)  500  reading
D6       NPH               both runs (survival broken)               1000   reading
D7       CW                both runs (censoring broken)              1000   reading
M1       C (true)          mutation ``same_half``, both runs         500    Wilson lower >= 0.90
M2       D1's fits         mutation ``permute_x``, survival          1000   Wilson upper <= 0.20
L1       C, n = 8000       size, both runs                           500    reading
=======  ================  ========================================  =====  =====================

L1 reads the fitted-curve effect at a larger ``n`` (the scope has no upper limit on ``n``;
study design review m4). Every other cell draws ``n = 2000``.

"either" is the share of keys in which either run rejects (a withheld run counts as one), a
reading. The size readings of the D and L cells are declared readings: a Wilson lower limit
above 0.075 on a correctly specified run is a defect suspect, a blocker for that run's rule
until diagnosed, as an O cell's red is. A withheld test counts as a rejection in a size or
control reading and on any correctly specified run, and as a non-rejection in a power or
mutation reading, the unfavourable side of each; ``gates.csv`` counts the withheld readings. M2 reads D1's fits:
the D1 key reads its survival run a second time with the rows of ``X`` permuted, so M2 adds no
fits.

**Declared state.** P0 (:data:`P0_SUMMARY`) fixed :data:`GAMMA`, and the design test reads its
summary against the rule. The first P0 (``claude/x131b-p0-ckpt`` 04e8915f) and the declared run at
``4e179ed7`` ran before Fix-21, which fits the engine's nuisance hazards on the window up to the
last target time; every fit they read moved, so that run is a pilot only and P0 reran on the
windowed fits (2026-12-07) under the same rule and seeds, at ``a5216542`` (its records were drawn
there; the summary was committed at ``7aa0c192``). It selected the same sizes: ``INT55c`` read
0.475, 0.67 and 0.885 at 0.55, 0.6 and 0.7, ``CINT`` 0.975 and ``CINTc`` 0.915 at 0.55 (the first P0
read 0.50, 0.69, 0.895, 0.97 and 0.925). The rule does not refit ``INT55``, so it keeps 0.55; the
Part B pilot's 91 of 91 and the pre-fix run's D1 of 0.995 support it, and the window moved its
neighbours by at most 0.025. On P0's windowed fits Part A's global test rejected the selected laws'
broken runs in at most 3.5% of fits (Wilson upper limits at most 0.070), so their misses are
invisible to it. The rerun's design check (cleverly-beta-plans
``rows/X131/study-B-window-check.md``) passed with its amendments adopted, so
:data:`DECLARATION_PENDING` is empty and the declared run may start.

**The primary phase** is Part A's sanity row on fresh seeds: :data:`PRIMARY_REPLICATES` fits of
law ``C``, each reporting the risk difference at ``t80`` against its exact value. It shows the
fit whose curves the test reads is the correctly specified fit it is declared to be.

**Seeds.** Each cell has its own named stream (:data:`STREAMS`); P0 and smokes draw from their
own. A key's sample seed is a 64-bit value from this study's :data:`SEED` (:func:`sample_seed`),
so no key repeats a Part A key; the fit's ``random_state`` is a separate 32-bit value
(:func:`fit_seed`), and an oracle key's split seed is derived from it as the shipped path
derives a fit's.

**Red-cell reading** (declared before the run; plan section 5). An O cell above its gate is a
blocker for both rules. An F cell above its gate with its O cell green narrows the rule as the
plan maps it (F2 to survival and one cause, the observed-share range recomputed; F1 leaves the
rule descriptive). A red D1 or D3 narrows its rule to competing risks, a red D2 or D4 to
survival; both red leave it descriptive. M1 below its gate is a blocker; M2 above its gate means
D1's detection is not shown to be covariate-borne, a blocker until diagnosed. A red primary is a
fit defect suspect. No threshold, count, law, interaction size or seed moves after a verdict is
seen.
"""

from __future__ import annotations

import hashlib
import math
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd

from cleverly.learners._fitting import seed_unset
from cleverly.survival import ContinuousSurvivalTMLE, _pit
from cleverly.survival import diagnostics as survival_diagnostics
from cleverly.survival.cox import CoxHazard
from tests.parallel import STUDY_JOBS
from tests.studies import _survival_calibration_laws as laws
from tests.studies import survival_calibration_continuous as part_a
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

N: Final[int] = part_a.N
PRIMARY_N: Final[int] = N
N_FOLDS: Final[int] = part_a.N_FOLDS
BINS: Final[int] = _pit.DEFAULT_BINS
LEVEL: Final[float] = survival_diagnostics.LOCAL_LEVEL
SEED: Final[int] = 2026120631
RESAMPLING_SEED: Final[int] = 2026120632

#: The interaction size of each Part B law, fixed by P0 (plan section 5, "Interaction sizes";
#: :data:`P0_SUMMARY`, on the windowed fits): ``INT55c`` read 0.475 at 0.55 and 0.67 at 0.6 and
#: was selected at 0.7 (0.885 of 200 fits); ``CINT`` (0.975) and ``CINTc`` (0.915) keep 0.55;
#: ``INT55`` keeps 0.55 on the Part B pilot's 91 of 91. The names stay whatever size the rule selects.
GAMMA: Final[Mapping[str, float]] = {"INT55": 0.55, "INT55c": 0.7, "CINT": 0.55, "CINTc": 0.55}

#: Why a declared run is refused, or ``""`` once the pre-run decisions are made.
DECLARATION_PENDING: Final[str] = ""


def law_of(name: str) -> laws.Law:
    """The law of a name: a Part B interaction law at its :data:`GAMMA`, else Part A's."""
    if name in GAMMA:
        return laws.interaction_law(name, GAMMA[name])
    return laws.LAWS[name]


#: Each law's 80th percentile of the observed time, from the law
#: (:func:`tests.studies._survival_calibration_laws.t80`), fixed here and recomputed by the
#: design test. Part A's laws keep Part A's values.
TARGET_TIME: Final[Mapping[str, float]] = {
    **{name: part_a.TARGET_TIME[name] for name in ("C", "Cc", "Ch", "INT", "INTc", "NPH", "CW")},
    "INT55": 1.302786,
    "INT55c": 1.020209,
    "CINT": 1.292322,
    "CINTc": 1.013785,
}

# ---- cells -------------------------------------------------------------------------------------

SIZE: Final = part_a.SIZE
POWER: Final = part_a.POWER
READING: Final = part_a.READING
#: The role of M2's reading: gated at the Wilson upper limit :data:`CONTROL_CEILING`.
CONTROL: Final = "control"
#: A run a cell does not read.
NONE: Final = "none"
RUNS: Final[tuple[_pit.Curve, _pit.Curve]] = part_a.RUNS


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
    survival : str
        The survival run's role: :data:`SIZE`, :data:`POWER`, :data:`READING`,
        :data:`CONTROL` or :data:`NONE`.
    censoring : str
        The censoring run's role.
    mutation : str or None
        The deliberate error of a mutation control (``_pit.split_test``'s hook).
    source : str or None
        The cell whose fits it reads, for M2; ``None`` when it draws its own.
    n : int
        The rows of each draw.
    """

    name: str
    law: str
    oracle: bool
    replicates: int
    survival: str
    censoring: str
    mutation: str | None = None
    source: str | None = None
    n: int = N

    def role(self, run: str) -> str:
        """The role of one run."""
        return self.survival if run == "survival" else self.censoring

    def runs(self) -> tuple[str, ...]:
        """The runs the cell reads."""
        return tuple(run for run in RUNS if self.role(run) != NONE)

    def readings(self) -> tuple[str, ...]:
        """The cell's property readings: its runs, and ``either`` when it reads both."""
        runs = self.runs()
        return (*runs, "either") if len(runs) == 2 and self.mutation is None else runs

    def null(self, run: str) -> bool:
        """Whether the run's curve is correctly specified, so its rejection rate is a size."""
        if self.mutation is not None:
            return False
        law = law_of(self.law)
        if run == "survival":
            return law.event == "cox"
        return law.censoring_kind == "cox"


SIZE_REPLICATES: Final[int] = 3_000
POWER_REPLICATES: Final[int] = 1_000
SATURATED_REPLICATES: Final[int] = 500
MUTATION_REPLICATES: Final[int] = 500
#: L1, a reading of the fitted-curve effect at a larger ``n`` (study design review m4): the
#: scope has no upper limit on ``n``, and the conservative tendency is argued not to vanish.
LARGE_N: Final[int] = 8_000
LARGE_REPLICATES: Final[int] = 500

CELLS: Final[Mapping[str, Cell]] = {
    cell.name: cell
    for cell in (
        Cell("F1", "C", False, SIZE_REPLICATES, SIZE, SIZE),
        Cell("F2", "Cc", False, SIZE_REPLICATES, SIZE, SIZE),
        Cell("F3", "Ch", False, SIZE_REPLICATES, SIZE, SIZE),
        Cell("O1", "C", True, SIZE_REPLICATES, SIZE, SIZE),
        Cell("O2", "Cc", True, SIZE_REPLICATES, SIZE, SIZE),
        Cell("O3", "Ch", True, SIZE_REPLICATES, SIZE, SIZE),
        Cell("D1", "INT55", False, POWER_REPLICATES, POWER, READING),
        Cell("D2", "INT55c", False, POWER_REPLICATES, POWER, READING),
        Cell("D3", "CINT", False, POWER_REPLICATES, READING, POWER),
        Cell("D4", "CINTc", False, POWER_REPLICATES, READING, POWER),
        Cell("D5", "INT", False, SATURATED_REPLICATES, READING, READING),
        Cell("D5c", "INTc", False, SATURATED_REPLICATES, READING, READING),
        Cell("D6", "NPH", False, POWER_REPLICATES, READING, READING),
        Cell("D7", "CW", False, POWER_REPLICATES, READING, READING),
        Cell("M1", "C", True, MUTATION_REPLICATES, POWER, POWER, mutation="same_half"),
        Cell("M2", "INT55", False, POWER_REPLICATES, CONTROL, NONE, "permute_x", "D1"),
        Cell("L1", "C", False, LARGE_REPLICATES, READING, READING, n=LARGE_N),
    )
}
#: The cell whose keys also read M2.
M2_SOURCE: Final[str] = "D1"

#: The gates: a size rate's 95% Wilson upper limit at most :data:`SIZE_CEILING`, a power
#: rate's lower limit at least :data:`POWER_FLOOR`, M1's at least :data:`MUTATION_FLOOR`, M2's
#: upper limit at most :data:`CONTROL_CEILING`.
SIZE_CEILING: Final[float] = part_a.SIZE_CEILING
POWER_FLOOR: Final[float] = part_a.POWER_FLOOR
MUTATION_FLOOR: Final[float] = part_a.MUTATION_FLOOR
CONTROL_CEILING: Final[float] = 0.20

FAMILY: Final[str] = "censored_pit_local"
PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(
        f"{cell.name}__{reading}" for cell in CELLS.values() for reading in cell.readings()
    )
}


def drawing_cells() -> tuple[Cell, ...]:
    """The cells that draw keys of their own (all but M2)."""
    return tuple(cell for cell in CELLS.values() if cell.source is None)


def fits() -> int:
    """The declared run's fits (the oracle cells and M2 fit nothing of their own)."""
    return sum(cell.replicates for cell in drawing_cells() if not cell.oracle)


# ---- seeds -------------------------------------------------------------------------------------

STREAMS: Final[Mapping[str, str]] = {cell.name: f"x131b-{cell.name}" for cell in drawing_cells()}
#: P0's stream and a smoke's stream (P0 draws with Part A's seed root, a smoke with this one).
PILOT_STREAM: Final[str] = "x131b-p0"
SMOKE_STREAM: Final[str] = "x131b-smoke"

PRIMARY_SCENARIO: Final[str] = "C"
PRIMARY_ESTIMAND: Final[str] = part_a.PRIMARY_ESTIMAND
PRIMARY_REPLICATES: Final[int] = 1_000
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {PRIMARY_SCENARIO: (PRIMARY_ESTIMAND,)}
SUBJECT: Final[str] = "cleverly-censored-pit-local"
GATES_ARTIFACT: Final[str] = "gates.csv"

STUDY = StudyRecord(
    name="local calibration of continuous-time survival curves",
    slug="survival-calibration-local",
    artifacts=ROOT / "tests" / "canonical" / "survival_calibration_local",
    document="docs/technical-reference/method-evidence/survival-calibration-local.md",
    anchor="local-calibration-of-continuous-time-survival-curves",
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
        "tests/studies/survival_calibration_local.py",
        "tests/studies/survival_calibration_local_properties.py",
        "tests/studies/survival_calibration_continuous.py",
        "tests/studies/_survival_calibration_laws.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.survival_calibration_local",
    properties_module="tests.studies.survival_calibration_local_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_ARTIFACT,),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "folds": N_FOLDS,
    "learners": 'CoxHazard("main") for the hazard and the censoring; main-terms logistic '
    "treatment model",
    "regressor": "local_calibration's default_regressor (HistGradientBoostingRegressor, "
    "max_iter=100, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, "
    "early_stopping=False), cloned per bin",
    "bins": BINS,
    "level": LEVEL,
    "split": "one split in half (_pit.split_rows), studentized, one-sided normal",
    "target_times": dict(TARGET_TIME),
    "interaction_sizes": dict(GAMMA),
    "switch_sizes": {name: laws.SWITCH[name] for name in ("NPH", "CW")},
    "cells": {
        name: {
            "law": cell.law,
            "oracle": cell.oracle,
            "replicates": cell.replicates,
            "survival": cell.survival,
            "censoring": cell.censoring,
            "mutation": cell.mutation,
            "source": cell.source,
        }
        for name, cell in CELLS.items()
    },
    "size_gate": f"95% Wilson upper limit <= {SIZE_CEILING}",
    "power_gate": f"95% Wilson lower limit >= {POWER_FLOOR}",
    "mutation_gate": f"95% Wilson lower limit >= {MUTATION_FLOOR}",
    "control_gate": f"95% Wilson upper limit <= {CONTROL_CEILING}",
    "withheld": "a rejection in a size or control reading, none in a power or mutation reading",
    "primary": f"sanity row: {PRIMARY_REPLICATES} fits of law C, {PRIMARY_ESTIMAND}",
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


# ---- the fit and the readings ------------------------------------------------------------------


def estimator(law: str, seed: int) -> ContinuousSurvivalTMLE:
    """Part A's study fit of one law at its :data:`TARGET_TIME`."""
    competing = law_of(law).competing
    return ContinuousSurvivalTMLE(
        (TARGET_TIME[law],),
        causes={1: "1", 2: "2"} if competing else None,
        cross_fit=True,
        n_folds=N_FOLDS,
        hazard_library=(CoxHazard("main"),),
        censoring_library=(CoxHazard("main"),),
        treatment_learner=part_a.treatment_model(),
        random_state=seed,
    )


def fit(law: str, frame: pd.DataFrame, seed: int) -> Any:
    """Fit one sample of ``law``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(law, seed).fit(
            frame,
            time="time",
            event="event",
            treatment=laws.TREATMENT,
            baseline=list(laws.COVARIATES),
        )


def draw(law: str, index: int, stream: str, group: str) -> pd.DataFrame:
    """One sample of ``law`` for replicate ``index`` of ``group`` on ``stream``, at the cell's
    ``n`` when ``group`` is a declared cell."""
    n = CELLS[group].n if group in CELLS else N
    return laws.draw(law_of(law), n, sample_seed(stream, group, index))


RUN_FIELDS: Final[tuple[str, ...]] = (
    "p",
    "statistic",
    "withheld",
    "global_p",
    "observed_share",
    "top_deviation",
)
RECORD_COLUMNS: Final[tuple[str, ...]] = (
    "group",
    "law",
    "replicate",
    "stream",
    "oracle",
    "n",
    "sample_seed",
    "fit_seed",
    "grid_end",
    "seconds",
    *(f"{run}_{field}" for run in RUNS for field in RUN_FIELDS),
    "permuted_p",
    "either_rejects",
)


def _top_deviation(predicted: np.ndarray) -> float:
    """The mean predicted deviation of the held-out tenth the regression puts furthest out."""
    deviation = ((predicted - 1.0 / predicted.shape[1]) ** 2).sum(axis=1)
    order = np.argsort(deviation, kind="stable")
    return float(deviation[np.array_split(order, survival_diagnostics.WHERE_GROUPS)[-1]].mean())


def _run_fields(
    statistic: float | None, p: float | None, predicted: np.ndarray | None, global_: Any
) -> dict[str, Any]:
    return {
        "p": math.nan if p is None else float(p),
        "statistic": math.nan if statistic is None else float(statistic),
        "withheld": p is None,
        "global_p": math.nan if global_.p_value is None else float(global_.p_value),
        "observed_share": global_.observed / global_.n,
        "top_deviation": math.nan if predicted is None else _top_deviation(predicted),
    }


def rejects(p: float, role: str, null: bool = False) -> bool:
    """Whether a reading counts as a rejection; a withheld test (``nan``) counts on the
    unfavourable side of its reading: a rejection in a size or control reading and on any run
    whose curve is correctly specified (``null``, where a rejection is a defect suspect), none in
    a power or mutation reading (study design review m2)."""
    if math.isnan(p):
        return role in (SIZE, CONTROL) or null
    return p < LEVEL


def oracle_arrays(
    law: str, frame: pd.DataFrame
) -> tuple[float, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """The draw's cut and the true curves' ``(before, through)`` arrays of each run."""
    time_ = frame["time"].to_numpy(dtype=float)
    grid_end = float(time_[time_ <= TARGET_TIME[law]].max())
    survival, censoring = laws.true_curves(law_of(law), frame, np.minimum(time_, grid_end))
    return grid_end, {"survival": (survival, survival), "censoring": (censoring, censoring)}


def _oracle_regressor(root: int, index: int) -> tuple[Any, Any]:
    """The split seed and the seeded default regressor of one run, as the shipped path derives
    them from a fit's seed (``diagnostics._local_seed``)."""
    sequence = np.random.SeedSequence([root, survival_diagnostics._LOCAL_SEED_KEY, index])
    split_seed, model_seed = sequence.spawn(2)
    regressor = seed_unset(
        survival_diagnostics.default_regressor(), int(model_seed.generate_state(1)[0])
    )
    return split_seed, regressor


def read_oracle(
    law: str, frame: pd.DataFrame, root: int, mutation: str | None
) -> tuple[float, dict[str, dict[str, Any]], float]:
    """Both runs of the test on the true curves of one draw."""
    time_ = frame["time"].to_numpy(dtype=float)
    status = frame["event"].to_numpy(dtype=int)
    grid_end, arrays = oracle_arrays(law, frame)
    X = frame[[laws.TREATMENT, *laws.COVARIATES]].to_numpy(dtype=float)
    out = {}
    for index, run in enumerate(RUNS):
        split_seed, regressor = _oracle_regressor(root, index)
        reading = _pit.local_reading(
            *arrays[run],
            time_,
            status,
            grid_end,
            run,
            X,
            regressor,
            split_seed,
            last=TARGET_TIME[law],
            _mutation=cast("_pit.LocalMutation | None", mutation),
        )
        global_ = _pit.pit_reading(
            *arrays[run], time_, status, grid_end, run, last=TARGET_TIME[law]
        )
        predicted = reading.predicted if reading.n_test else None
        out[run] = _run_fields(reading.statistic, reading.p_value, predicted, global_)
    return grid_end, out, math.nan


def read_fit(
    result: Any, frame: pd.DataFrame, permuted: bool
) -> tuple[float, dict[str, dict[str, Any]], float]:
    """Both runs of the shipped report path on a fit's own out-of-fold curves, and with
    ``permuted`` the survival run again with the rows of ``X`` permuted (M2)."""
    time_ = frame["time"].to_numpy(dtype=float)
    status = frame["event"].to_numpy(dtype=int)
    grid_end = float(result.record.grid_end)
    out = {}
    for run in RUNS:
        local = survival_diagnostics._local_reading(result, run, None, None)
        arrays = survival_diagnostics._curve_arrays(result.record, run)
        global_ = _pit.pit_reading(
            *arrays, time_, status, grid_end, run, last=survival_diagnostics._last(result)
        )
        out[run] = _run_fields(local.statistic, local.p_value, None, global_)
        if local.where is not None:
            out[run]["top_deviation"] = float(local.where[-1]["deviation"])
    permuted_p = math.nan
    if permuted:
        reading = survival_diagnostics._local_reading(
            result, "survival", None, None, _mutation="permute_x"
        )
        permuted_p = math.nan if reading.p_value is None else float(reading.p_value)
    return grid_end, out, permuted_p


def key_record(
    group: str,
    law: str,
    index: int,
    stream: str,
    *,
    oracle: bool,
    mutation: str | None = None,
    permuted: bool = False,
    frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """The record of one key: draw (unless given), fit or read the truth, read both runs."""
    if frame is None:
        frame = draw(law, index, stream, group)
    row: dict[str, Any] = {
        "group": group,
        "law": law,
        "replicate": index,
        "stream": stream,
        "oracle": oracle,
        "n": len(frame),
        "sample_seed": sample_seed(stream, group, index),
        "fit_seed": fit_seed(stream, group, index),
    }
    start = time.perf_counter()
    if oracle:
        grid_end, runs, permuted_p = read_oracle(law, frame, int(row["fit_seed"]), mutation)
    else:
        result = fit(law, frame, int(row["fit_seed"]))
        grid_end, runs, permuted_p = read_fit(result, frame, permuted)
    row["seconds"] = time.perf_counter() - start
    row["grid_end"] = grid_end
    for run in RUNS:
        for name, value in runs[run].items():
            row[f"{run}_{name}"] = value
    row["permuted_p"] = permuted_p
    p = [row[f"{run}_p"] for run in RUNS]
    # A withheld run counts as a rejection here, the size side of the reading.
    row["either_rejects"] = bool(any(math.isnan(v) or v < LEVEL for v in p))
    return row


def cell_record(
    cell: str, index: int, stream: str | None = None, frame: pd.DataFrame | None = None
) -> dict[str, Any]:
    """The declared record of replicate ``index`` of a drawing cell."""
    spec = CELLS[cell]
    if spec.source is not None:
        raise ValueError(f"{cell} reads {spec.source}'s fits and draws no keys")
    return key_record(
        cell,
        spec.law,
        index,
        STREAMS[cell] if stream is None else stream,
        oracle=spec.oracle,
        mutation=spec.mutation,
        permuted=cell == M2_SOURCE,
        frame=frame,
    )


def reading_p(record: Mapping[str, Any], cell: Cell, reading: str) -> float:
    """A cell reading's p-value in a key's record (M2 reads the permuted survival run)."""
    if cell.source is not None:
        return float(record["permuted_p"])
    return float(record[f"{reading}_p"])


# ---- the primary phase --------------------------------------------------------------------------


def primary_truth() -> float:
    """The exact risk difference at ``t80`` of law ``C`` (Part A's)."""
    return part_a.primary_truth()


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with its exact truth."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return laws.draw(scenario, n, seed), {PRIMARY_ESTIMAND: primary_truth()}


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
    rows = part_a.primary_rows(
        frame, truth_map, scenario, index, replicate_seed(STUDY, scenario, index)
    )
    return [{**row, "implementation": SUBJECT} for row in rows]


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


def gated_readings() -> list[tuple[str, str, str]]:
    """``(cell, run, role)`` of every gated reading."""
    return [
        (cell.name, run, cell.role(run))
        for cell in CELLS.values()
        for run in cell.runs()
        if cell.role(run) in (SIZE, POWER, CONTROL)
    ]


def family_pass_probability(
    size: float, power: float, mutation: float = 0.999, control: float = 0.05
) -> float:
    """The chance that every gate passes, the gates independent, at common true rates.

    M2 reads D1's fits, so its gate is not independent of D1's; at M2's rate of about 0.05 and
    D1's of about 1 the dependence moves the product by far less than its rounding."""
    total = 1.0
    for cell, _run, role in gated_readings():
        spec = CELLS[cell]
        if role == CONTROL:
            total *= control_pass_probability(spec.replicates, control)
        elif spec.mutation is not None:
            total *= power_pass_probability(spec.replicates, mutation, MUTATION_FLOOR)
        elif role == SIZE:
            total *= size_pass_probability(spec.replicates, size)
        else:
            total *= power_pass_probability(spec.replicates, power)
    return total


def reading_verdict(cell: Cell, reading: str, k: int, r: int, withheld: int = 0) -> dict[str, Any]:
    """One declared reading's count, rate, Wilson interval and verdict."""
    role = READING if reading == "either" else cell.role(reading)
    low, high = (float(v) for v in wilson(k, r))
    if role == SIZE:
        verdict = "pass" if high <= SIZE_CEILING else "red"
    elif role == CONTROL:
        verdict = "pass" if high <= CONTROL_CEILING else "red"
    elif role == POWER:
        floor = MUTATION_FLOOR if cell.mutation is not None else POWER_FLOOR
        verdict = "pass" if low >= floor else "red"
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
        "withheld": withheld,
        "rate": k / r,
        "wilson_low": low,
        "wilson_high": high,
        "verdict": verdict,
    }


def gate_verdicts(records: pd.DataFrame) -> pd.DataFrame:
    """Each declared reading's count, rate, Wilson interval and verdict from the run's records
    (:data:`RECORD_COLUMNS`, one per key; M2 reads D1's)."""
    out = []
    for cell in CELLS.values():
        rows = records.loc[records["group"] == (cell.source or cell.name)]
        r = len(rows)
        if r == 0:
            continue
        for reading in cell.readings():
            if reading == "either":
                k = int(rows["either_rejects"].sum())
                withheld = int(rows[[f"{run}_p" for run in RUNS]].isna().any(axis=1).sum())
            else:
                role, null = cell.role(reading), cell.null(reading)
                values = [reading_p(row, cell, reading) for _, row in rows.iterrows()]
                k = int(sum(rejects(p, role, null) for p in values))
                withheld = int(sum(math.isnan(p) for p in values))
            out.append(reading_verdict(cell, reading, k, r, withheld))
    return pd.DataFrame(out)


#: The committed P0 summary (:mod:`tests.studies.survival_calibration_local_pilot`).
P0_SUMMARY: Final[Path] = Path(__file__).with_name("survival_calibration_local_p0.json")

__all__ = [
    "CELLS",
    "CONFIGURATION",
    "DECLARATION_PENDING",
    "FAMILY",
    "GAMMA",
    "PROPERTY_CELLS",
    "RECORD_COLUMNS",
    "STREAMS",
    "STUDY",
    "TARGET_TIME",
    "Cell",
    "cell_record",
    "draw",
    "draw_and_fit",
    "draw_from_seed",
    "draw_scenario",
    "estimator",
    "family_pass_probability",
    "fit",
    "gate_verdicts",
    "key_record",
    "law_of",
    "primary_truth",
    "reading_p",
    "reading_verdict",
    "rejects",
    "sample_seed",
]
