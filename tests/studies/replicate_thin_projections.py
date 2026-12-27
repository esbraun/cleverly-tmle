r"""Evidence for replicate-weight intervals that few sampling units decide (``replicate-thin-projections``, X336).

The subject is the reported interval of a projection coefficient under a replicate-weight design: the
difference projection and ``msm=`` of :class:`~cleverly.estimators.TMLE`, ``msm=`` of
:class:`~cleverly.longitudinal.LTMLE`, and the calibration and risk difference of a score assessment.
Its influence curve carries a leverage correction matched to the design's variance, and it reads a
Student t at the degrees of freedom of that variance, where the sampling units that decide it give fewer
than 40. The study asks whether the 95% interval covers 0.95 where a feature is 1 in 6 to 9 of 80
sampling units, whether the joint Wald test keeps its level where those units fill their strata, and
whether an estimate that rests on every unit keeps its interval. The same fits read without the
correction, at the design's degrees of freedom, cover 0.88 to 0.91.

**Laws.** :mod:`tests.studies.replicate_thin_projections_law` states them. A sample has 80 units of 25 rows,
and the effect of treatment varies by unit and strongly with a covariate that is not in the basis. Without
that the projection's own piece of the influence curve would vanish at the truth. Leaving the piece out
moves the standard error by 24% in ``dense_jkn``, by 13% in the risk difference and by 10 to 15% in
``proj_fill``, ``msm_boot`` (V) and ``ltmle_jkn`` (600 to 1,500 fits), which the SE gate fails. It moves
the other thin estimates by 3 to 6%, inside the band. No gate sees the
leverage correction of this piece alone, which moves a standard error by at most 0.4%: the exact tests of
``tests/unit/test_replicate_projection_leverage.py`` settle it.

==============  ================================  =============================  =======
cell            design and estimator              gated                          kept
==============  ================================  =============================  =======
``proj_jkn``    JKn, lognormal weights,           V                              60,000
                difference projection
``proj_fill``   JKn, lognormal weights, the thin  V; the joint test of V and X   60,000
                units fill three strata
``proj_brr``    balanced repeated replication     V                              60,000
``msm_boot``    bootstrap, 200 replicates,        V, A V                         60,000
                ``TMLE(msm=)``
``ltmle_jkn``   JKn, ``LTMLE(msm=)``              V, regimen times V             160,000
``score_brr``   BRR, score assessment of V        calibration of V; the risk     240,000
                                                  difference, at the dense band
``dense_jkn``   JKn, lognormal weights, V on 12   every coefficient              60,000
                of the 25 rows of each unit
``jack_msm``    cluster jackknife                 none, reported                 2,000
``refit_msm``   JK1, replicates refitted          none, reported                 2,000
==============  ================================  =============================  =======

The thin units hold 55 rows (10, 10, 9, 8, 7, 6 and 5), 54 in ``proj_fill`` (9 in each of six) and 90 in ``ltmle_jkn``. A
variance from refitted estimates holds the leverage already, so ``jack_msm`` and ``refit_msm`` change their
reference alone.

**Fits.** One split of five folds that keeps a sampling unit whole, with a declared treatment mechanism
and outcome regressions that hold every term of the law; ``refit_msm`` fits in sample, as that variance
asks. Kept fits, attempts and shards are those of ``projection-thin-cells``. A sizing pilot of 20,000 fits a
cell on its own seed set the two larger sizes (:data:`SIZED`), so that the predicted misses of all gates sum
below 0.10. In it the risk difference covered 0.9389 (0.0017) and V of ``ltmle_jkn`` 0.9460 (0.0016).

**Readings.** ``corrected`` is the shipped interval or p-value. ``first_order`` is the same estimate of the
same fit on the curve without the correction, at the design's degrees of freedom: what the library
reported before X336. ``unmatched``, in ``proj_fill`` alone, corrects each unit as a clustered fit does, at
that fit's degrees of freedom. It counts the leverage twice where thin units share a stratum, because the
design's variance subtracts stratum means already.

**Gates** (:func:`gate_table`, published as ``gates.csv``) are those of
:mod:`tests.studies.projection_thin_cells`, fixed in the plan.

* *coverage*: the exact 99% interval lies in [0.94, 0.97] for a thin coefficient, and in [0.935, 0.965]
  for a dense one and the risk difference.
* *se_ratio*: the 99% bootstrap interval of the root-mean-square SE over the SD of the estimate lies in
  [0.93, 1.07], for the same estimates.
* *joint*: the exact 99% interval of the rejection rate of the true coefficients at 0.05 lies in
  [0.03, 0.06].
* *control*: the first-order interval of each thin coefficient fails the coverage gate, with its
  interval wholly below 0.95.
* *se_control*: the ``unmatched`` standard error of V fails the SE gate, with its interval wholly above 1.
  Elsewhere the thin units are placed at random and the two corrections agree within 0.1%.
* *joint_control*: the test on the first-order curves fails the joint gate, with its interval wholly above
  0.05.
* *width*: each dense coefficient, the intercept of each thin cell and the risk difference are on average
  less than 0.5% wider than their first-order intervals.
* *withheld*: at most 1% of a gated cell's attempts are withheld or refuse for a reason no entry names.

**Red reading,** declared before the run. Any failed gate stops the merge and returns the row to its plan:
no part of the rule ships alone. A low SE ratio in one cell points at that design's variance or that
route's pieces, and a low one in every thin cell at the correction. A high SE ratio in ``proj_fill`` alone
points at leverage counted twice. Coverage that is off with a green SE ratio points at the degrees of
freedom, except for the risk difference. That estimate squares the average effect, so it has a bias of about
0.11 of its standard deviation with or without the correction, and it is expected to cover 0.939 to 0.941. The
joint test alone points at its simulated reference. A red width means that the correction reaches
estimates that do not rest on the thin units. A control that passes makes its cell uninformative, and the
cell is designed again. The reported cells decide nothing. No red gate moves a band, a size, a law or
a seed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd

from cleverly import effect_curves
from cleverly.exceptions import CleverlyError
from cleverly.inference import _projection_leverage as leverage
from cleverly.inference import influence
from cleverly.inference.replicate import estimate_df, replicate_variance
from tests.parallel import STUDY_JOBS
from tests.studies import projection_thin_cells as thin
from tests.studies import replicate_thin_projections_law as laws
from tests.studies import snmm_near_floor as near
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.projection_thin_cells import FIRST_ORDER, JOINT, SHIPPED, property_cell
from tests.studies.replicate_thin_projections_law import Law

SEED: Final[int] = 2026122541
RESAMPLING_SEED: Final[int] = 2026122542
#: The root of the property draws; :func:`sample_rng` spawns every attempt from it.
PROPERTY_SEED: Final[int] = 2026122543
#: The root of a smoke's property draws, so a smoke never draws a declared sample.
SMOKE_SEED: Final[int] = 2026122544
#: The root of the sizing pilot, which is no part of the evidence.
PILOT_SEED: Final[int] = 2026122545

SUBJECT: Final[str] = "cleverly-replicate-thin-projections"
FAMILY: Final[str] = "replicate_projection_calibration"

# ---- the cells -----------------------------------------------------------------------------------

KEPT: Final[int] = 60_000
REPORTED: Final[int] = 2_000
#: The cells that keep more fits, because the pilot put a true coverage near the edge of a band.
SIZED: Final[Mapping[str, int]] = {"ltmle_jkn": 160_000, "score_brr": 240_000}
#: The correction of a clustered fit under the design's variance, which counts the leverage twice.
UNMATCHED: Final[str] = "unmatched"
#: The score's risk difference, which rests on every row and reads the dense band.
RISK: Final[str] = "risk"


@dataclass(frozen=True)
class Cell(thin.Cell):
    """One fit set, with the gates of ``projection-thin-cells``.

    Parameters
    ----------
    law : Law
        What it draws and fits.
    unmatched : bool
        Whether the cell also reads the correction that ignores the strata.
    """

    law: Law
    unmatched: bool = False

    def replicates(self, target: str) -> int:
        """Every target of a cell is read on every kept fit."""
        return self.kept

    def band(self, target: str) -> tuple[float, float]:
        """The dense band for the risk difference, else the band of the cell."""
        return thin.COVERAGE_BANDS["dense" if target == RISK else self.kind]

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        """The ``(target, reading)`` pairs of the cell, in published order."""
        extra = ((target, UNMATCHED) for target in self.targets) if self.unmatched else ()
        return (*super().pairs, *extra)

    def role(self, target: str, reading: str) -> str:
        """``positive`` for a gated row, ``control`` for a gated control, else ``diagnostic``."""
        if reading == UNMATCHED:
            return "control" if target in self.gated else "diagnostic"
        if reading == FIRST_ORDER and target == RISK:
            return "diagnostic"
        return super().role(target, reading)


def _cells() -> dict[str, Cell]:
    point: dict[str, Any] = {"control": True, "widths": ("one",)}
    msm = ("V", "a_V")
    cells = [
        Cell(
            "proj_jkn", "thin", 1, KEPT, Law("projection", "JKn", laws.SEVEN, weighted=True),
            ("V",), **point,
        ),
        Cell(
            "proj_fill", "thin", 2, KEPT,
            Law("projection", "JKn", laws.FILLED, fills=True, weighted=True, terms=("V", "X")),
            ("V",), joint=True, joint_control=True, unmatched=True, **point,
        ),
        Cell("proj_brr", "thin", 3, KEPT, Law("projection", "BRR", laws.SEVEN), ("V",), **point),
        Cell("msm_boot", "thin", 4, KEPT, Law("msm", "bootstrap", laws.SEVEN), msm, **point),
        Cell("ltmle_jkn", "thin", 5, KEPT, Law("ltmle", "JKn", laws.NINE), ("V", "d_V"), **point),
        Cell(
            "score_brr", "thin", 6, KEPT, Law("score", "BRR", laws.SEVEN), ("V", RISK),
            control=True, widths=("one", RISK),
        ),
        Cell(
            "dense_jkn", "dense", 7, KEPT, Law("projection", "JKn", laws.EVERY, weighted=True),
            ("one", "V"), widths=("one", "V"),
        ),
        Cell(
            "jack_msm", "reported", 8, REPORTED,
            Law("msm", "none", laws.SEVEN, variance="jackknife"), reported=msm,
        ),
        Cell(
            "refit_msm", "reported", 9, REPORTED,
            Law("msm", "JK1", laws.SEVEN, variance="refit"), reported=msm,
        ),
    ]  # fmt: skip
    return {
        cell.name: dataclasses.replace(cell, kept=SIZED.get(cell.name, cell.kept)) for cell in cells
    }


CELLS: Final[Mapping[str, Cell]] = _cells()

PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(
        property_cell(cell.name, *reading) for cell in CELLS.values() for reading in cell.pairs
    )
}

# ---- one kept fit --------------------------------------------------------------------------------

#: The modules that call :func:`cleverly.inference._projection_leverage.correct` by their own name.
_CORRECTED: Final[tuple[Any, ...]] = (leverage, influence, effect_curves)


def sample_rng(cell: str, replicate: int, attempt: int, root: int = PROPERTY_SEED) -> Any:
    """The generator of one attempt: a function of its key alone, 128 bits wide."""
    sequence = np.random.SeedSequence(
        entropy=root, spawn_key=(CELLS[cell].code, replicate, attempt)
    )
    return np.random.default_rng(sequence)


@dataclass(frozen=True)
class _Corrections:
    """The corrections one fit could make of a coefficient vector.

    Parameters
    ----------
    shipped : Corrected
        What the fit uses.
    first_order : ndarray
        The curve with no correction.
    unmatched : Corrected or None
        The correction of a clustered fit.
    """

    shipped: Any
    first_order: np.ndarray
    unmatched: Any


@contextlib.contextmanager
def _recorded(unmatched: bool) -> Iterator[list[_Corrections]]:
    """Record the curves of every correction a fit makes. The fit itself is unchanged."""
    shipped = leverage.correct
    kept: list[_Corrections] = []

    def correct(pieces: Any, jacobian: Any, n: int, *, fixed: Any = None, **settings: Any) -> Any:
        out = shipped(pieces, jacobian, n, fixed=fixed, **settings)
        plain = leverage.first_order_curve(pieces, jacobian, n, fixed)
        other = None
        if unmatched:
            other = shipped(pieces, jacobian, n, fixed=fixed, **settings | {"replicates": None})
        kept.append(_Corrections(out, plain, other))
        return out

    for module in _CORRECTED:
        module.correct = correct
    try:
        yield kept
    finally:
        for module in _CORRECTED:
            module.correct = shipped


def _read_as(estimate: Any, record: _Corrections, reading: str) -> Any:
    """A linearized estimate on another curve of its fit, with the design's variance."""
    (part,) = estimate.deciding
    a, design = part.coefficients, estimate.replicate.design
    corrected = record.shipped.curve @ a
    curve = np.asarray(estimate.influence_curve, dtype=float)
    # A reported curve is on the outcome's own scale, and the recorded ones may not be.
    scale = float(curve @ corrected) / float(corrected @ corrected)
    if not np.allclose(curve - curve.mean(), scale * (corrected - corrected.mean())):
        raise AssertionError(f"{estimate.name}: the recorded curve is not the reported one")
    deciding: tuple[Any, ...] = ()
    if reading == UNMATCHED:
        plain = scale * (record.unmatched.curve @ a)
        # The joint test reads the simulated law of the same units.
        deciding = (leverage.DecidingCombination(record.unmatched.design, a),)
        df = min(estimate_df(design), deciding[0].deciding_df)
    else:
        plain = scale * (record.first_order @ a)
        df = estimate_df(design, plain)
    return dataclasses.replace(
        estimate,
        influence_curve=plain,
        variance=float(replicate_variance(plain, design)),
        deciding=deciding,
        deciding_df=None,
        reference_df=df,
        score_offset=0.0,
    )


def _at_the_design(estimate: Any) -> Any:
    """An estimate whose variance reads refitted estimates, at the reference of the whole fit."""
    return dataclasses.replace(
        estimate, deciding=(), deciding_df=None, reference_df=estimate.design_df
    )


@dataclass(frozen=True)
class Kept:
    """One kept fit: its readings, the units and rows of its targets, and its lost attempts."""

    readings: Mapping[tuple[str, str], Mapping[str, float]]
    units: Mapping[str, float]
    rows: Mapping[str, float]
    attempts: int
    lost: Mapping[str, int]


def read_fit(cell: Cell, result: Any, records: list[_Corrections]) -> Any:
    """Every reading of a fit, and the units and rows that decide each target."""
    estimates = dict(result.estimates)
    names = dict(zip(laws.truths(cell.law), estimates, strict=True))
    read: dict[str, Mapping[str, Any]] = {SHIPPED: estimates}
    for reading in dict.fromkeys(reading for _, reading in cell.pairs if reading != SHIPPED):
        if cell.law.variance == "linearized":
            (record,) = records
            read[reading] = {
                name: _read_as(item, record, reading) for name, item in estimates.items()
            }
        else:
            read[reading] = {name: _at_the_design(item) for name, item in estimates.items()}
    readings: dict[tuple[str, str], Mapping[str, float]] = {}
    units, rows = {JOINT: math.nan}, {JOINT: math.nan}
    truth = {names[short]: value for short, value in laws.truths(cell.law).items()}
    for target, reading in cell.pairs:
        if target == JOINT:
            readings[target, reading] = thin.joint_reading(result, read[reading], truth)
            continue
        readings[target, reading] = thin.reading_of(read[reading][names[target]])
        (part,) = estimates[names[target]].deciding
        units[target], rows[target] = part.deciding_df + 1.0, part.row_count
    return readings, units, rows


def kept_fit(cell: Cell, rngs: Any) -> Kept:
    """The first attempt that is kept, with a count of the attempts lost before it.

    Parameters
    ----------
    cell : Cell
        The fit set.
    rngs : Callable
        ``rngs(attempt)`` is the generator of that attempt.

    Raises
    ------
    AssertionError
        After :data:`~tests.studies.projection_thin_cells.MAX_ATTEMPTS`, which stops the run.
    """
    lost = dict.fromkeys(thin.LOST, 0)
    for attempt in range(thin.MAX_ATTEMPTS):
        frame = laws.draw(cell.law, rngs(attempt))
        try:
            with warnings.catch_warnings(), _recorded(cell.unmatched) as records:
                warnings.simplefilter("ignore")
                result = laws.fit(cell.law, frame)
        except CleverlyError as error:
            lost[near.refusal_kind(error)] += 1
            continue
        if not all(estimate.supplies_inference for estimate in result.estimates.values()):
            lost["withheld"] += 1
            continue
        return Kept(*read_fit(cell, result, records), attempt + 1, lost)
    raise AssertionError(f"{cell.name}: no attempt of {thin.MAX_ATTEMPTS} was kept; lost {lost}")


def truth_of(cell: Cell, target: str) -> float:
    """The truth of an estimate, and the tested terms of a joint test."""
    own = laws.truths(cell.law)
    return float(len(own) - 1) if target == JOINT else float(own[target])


# ---- the gates and the readings ------------------------------------------------------------------


def split_name(cell: str) -> tuple[Cell, str, str]:
    """The cell, target and reading of a published property cell."""
    return thin.split_name(cell, CELLS)


def gate_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every declared gate on the property rows (:func:`tests.studies.projection_thin_cells.gate_table`)."""
    return thin.gate_table(rows, CELLS, STUDY)


def attempt_table(rows: pd.DataFrame) -> pd.DataFrame:
    """What each fit set's coverage leaves out, one row per fit set."""
    return thin.attempt_table(rows, CELLS)


def reference_table(rows: pd.DataFrame) -> pd.DataFrame:
    """What decides each target and what its interval does, one row per target and reading.

    The degrees of freedom are those of the reference, by their median, and ``width`` is the mean over that
    of the first-order interval of the same fits. A joint test has its rejection rates at 0.05 and 0.01.
    """
    groups = dict(tuple(rows.groupby("cell", sort=False)))
    out = []
    for cell in CELLS.values():
        for target, reading in cell.pairs:
            group = groups[property_cell(cell.name, target, reading)]
            size = len(group)
            record: dict[str, Any] = {
                "cell": cell.name, "target": target, "reading": reading, "kept": size,
                "median_df": float(group["reference_df"].median()),
                "median_rows": float(group["deciding_rows"].median()),
            }  # fmt: skip
            if target == JOINT:
                thin.share(record, "rejected_05", int(group["rejected"].sum()), size)
                thin.share(record, "rejected_01", int((group["pvalue"] < 0.01).sum()), size)
            else:
                plain = groups[property_cell(cell.name, target, FIRST_ORDER)]
                psi = group["estimate"].to_numpy(float)
                error = group["std_error"].to_numpy(float)
                thin.share(record, "covered", int(group["covered"].sum()), size)
                record["se_ratio"] = near.rms_ratio(psi, error)
                record["width"] = float(group["width"].mean() / plain["width"].mean())
            out.append(record)
    return pd.DataFrame(out)


# ---- the record and the primary phase ------------------------------------------------------------

#: The primary phase: the gated estimates of the thin cells, on this study's replicate seeds. It reads the
#: shared truth gates (bias, a 0.90 coverage floor), as every study does.
PRIMARY_REPLICATES: Final[int] = 2_000
PRIMARY_N: Final[int] = laws.ROWS
GATES_FILE: Final[str] = thin.GATES_FILE
#: The columns of the property rows that :func:`gate_table` reads.
GATE_READS: Final[tuple[str, ...]] = thin.GATE_READS
ATTEMPTS_FILE: Final[str] = thin.ATTEMPTS_FILE
REFERENCES_FILE: Final[str] = "references.csv"

SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {
    name: cell.gated for name, cell in CELLS.items() if cell.kind == "thin"
}

STUDY = StudyRecord(
    name="projection coefficients with few deciding sampling units",
    slug="replicate-thin-projections",
    artifacts=ROOT / "tests" / "canonical" / "replicate_thin_projections",
    document="docs/technical-reference/method-evidence/replicate-thin-projections.md",
    anchor="projection-coefficients-with-few-deciding-sampling-units",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=SUBJECT,
    reference=None,
    failure_bound={SUBJECT: 0.0},
    calibration_efficiency_ratio=False,
    modules=(
        "tests/studies/replicate_thin_projections.py",
        "tests/studies/replicate_thin_projections_law.py",
        "tests/studies/replicate_thin_projections_properties.py",
        "tests/studies/projection_thin_cells.py",
        "tests/studies/projection_thin_cells_law.py",
        "tests/studies/snmm_near_floor.py",
        "tests/studies/snmm_cell_floor.py",
        "tests/studies/known_sample_weights_law.py",
        "tests/studies/known_sample_weights_pilot.py",
        "tests/studies/repeated_sizing.py",
    ),
    runner_module="tests.studies.replicate_thin_projections",
    properties_module="tests.studies.replicate_thin_projections_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_FILE, ATTEMPTS_FILE, REFERENCES_FILE),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": f"one split of {laws.N_FOLDS} folds of whole sampling units, in sample under refit",
    "learners": "outcome regressions on the terms of the law; the treatment mechanism declared",
    "kept_fit": "the first attempt of the replicate's stream that returns with every interval",
    "control": "the same fit on its first-order curve, at the design's degrees of freedom",
    "cells": {
        cell.name: {
            "design": cell.law.design,
            "variance": cell.law.variance,
            "thin_units": len(cell.law.thin),
            "thin_rows": sum(cell.law.thin),
            "kept": cell.kept,
            "gated": list(cell.gated),
            "joint": cell.joint,
            "widths": list(cell.widths),
        }
        for cell in CELLS.values()
    },
    "coverage_bands": {kind: list(band) for kind, band in thin.COVERAGE_BANDS.items()},
    "joint_band": list(thin.JOINT_BAND),
    "se_ratio_band": list(thin.SE_RATIO_BAND),
    "width_limit": thin.WIDTH_LIMIT,
    "withheld_limit": thin.WITHHELD_LIMIT,
}


def _primary_rng(seed: int, attempt: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(attempt,)))


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt's sample under one replicate seed, and the scenario's truths."""
    cell = CELLS[scenario]
    if n != cell.n:
        raise ValueError(f"{scenario} is declared at n = {cell.n}, not {n}")
    truths = {name: truth_of(cell, name) for name in SCENARIOS[scenario]}
    return laws.draw(cell.law, _primary_rng(seed, 0)), truths


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt of primary replication ``replicate``, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(scenario: str, replicate: int) -> list[dict[str, Any]]:
    """The replication rows of one primary kept fit."""
    cell = CELLS[scenario]
    seed = replicate_seed(STUDY, scenario, replicate)
    kept = kept_fit(cell, functools.partial(_primary_rng, seed))
    return [
        thin.primary_row(
            SUBJECT, cell, replicate, name, truth_of(cell, name), kept.readings[name, SHIPPED]
        )
        for name in SCENARIOS[scenario]
    ]


def _primary_draw(key: tuple[str, int, int]) -> pd.DataFrame:
    """The first attempt's sample, drawn outside the fit so that a defect of the law stops the run."""
    return draw_from_seed(key[0], key[2], replicate_seed(STUDY, key[0], key[1]))[0]


def _primary_fit(key: tuple[str, int, int], drawn: Any) -> list[dict[str, Any]]:
    return primary_rows(key[0], key[1])


def shard_keys(replicates: int, shard: tuple[int, int] | None = None) -> list[tuple[str, int]]:
    """The ``(scenario, replicate)`` keys of a run, or of one shard of it."""
    return [
        (scenario, index)
        for scenario in SCENARIOS
        for index in range(replicates)
        if replication.in_shard(index, shard)
    ]


def draw_and_fit(
    *,
    replicates: int,
    n: int,
    n_jobs: int = STUDY_JOBS,
    shard: tuple[int, int] | None = None,
) -> replication.PhaseResult:
    """Fit every declared primary replication, or one shard of them, one checkpoint per key."""
    if n != PRIMARY_N:
        raise ValueError(f"the study is declared at n = {PRIMARY_N}, not {n}")
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario, index in shard_keys(replicates, shard)],
        _primary_fit,
        draw=_primary_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=SUBJECT,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    rows = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])


__all__ = [
    "CELLS",
    "PROPERTY_CELLS",
    "STUDY",
    "attempt_table",
    "draw_and_fit",
    "gate_table",
    "reference_table",
    "shard_keys",
]
