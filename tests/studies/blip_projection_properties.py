r"""Property rows, verdicts and pilots of ``blip-projection`` (X99, plan rev 6.6, 5.3-5.5).

The tables :data:`~tests.studies.blip_projection.SCENES` and
:data:`~tests.studies.blip_projection.READERS` are the one list of what a stream draws, what it
fits and what each row reads.  :class:`Plan` turns them into the property loop of one record:
this study's, or the ladder's (:mod:`tests.studies.blip_projection_ladder_properties`).

=========================  ======================================================================
family                     cells and rule
=========================  ======================================================================
``interval_calibration``   the 37 coefficient rows of P-cf, Q-cf, K-cf, S-cf, V-cf and N-sl: the
                           shipped rule, the 99% SE-ratio interval inside [0.93, 1.07] and the
                           exact 99% coverage interval inside [0.92, 0.98].  C-later's three
                           ``term_dropped_control`` rows: the SE-ratio interval below 0.93.
                           P-is's five rows (``REPORTING_CALIBRATION``) and SNM-S's seven:
                           reported (diagnostic)
``simultaneous_coverage``  one joint Wald row per calibration cell, :math:`T \le \chi^2_{df,0.95}`
                           with :math:`T` on the reported ``covariance()``: the exact coverage
                           interval inside [0.92, 0.98]; P-is's reported
``double_robustness``      the six D-* rows a both-wrong limit moves by 0.3 SD or more
                           (``WITNESSED``): the 99% bias interval inside 0.10 SD, and the SE
                           ratio in the union band (0.1, 10)
``bias``                   C-pre, C-V, C-untargeted (controls): the bias interval beyond 0.10 SD;
                           the other fourteen D-* rows and SNM-P0's paired ``BlipProjection``
                           rows (positives): inside it
``structural_comparison``  SNM-S paired against S-cf, and SNM-P0 against the structural limit:
                           reported, no verdict
=========================  ======================================================================

A law-N row also carries its fit's nuisance RMSEs (``NUISANCE_COLUMNS``), and the summary
publishes each cell's means beside its verdict (review M3).

**Streams.**  A key is ``(scene, replicate, budget, stage)``.  Its draw is
``stream_seed(record, f"{stage}_sample", scene, replicate)`` and its folds
``stream_seed(record, f"{stage}_fit", scene, replicate)``; every fit of a scene's draw shares the
folds seed.  A replicate that raises is not redrawn; it costs every cell of its scene one
replicate, judged at :data:`FAILURE_BOUND`.

**Pilots** (plan 5.4).  ``python -m tests.studies.blip_projection_properties --pilot pilot
--output DIR --scenes ...`` fits every row of the named scenes on the ``pilot`` stream (400 draws
each), except that a calibration cell's pilot fits only its coefficient and joint rows; any
declared scene may be piloted (review M4), and P-cf's pilot is the primary's, which fits P-cf's
configuration on its own seed.  ``--pilot extpilot`` fits the calibration cells, and the robustness cells D-*
when named (re-review 2 minor 4), on the ``extpilot`` stream (2,000).  ``--replicates FIRST
STOP`` keeps a pilot to the replicates ``FIRST <= r < STOP``, so a pilot splits across runners;
``--read`` of every part's rows file reads the whole.  ``--paired-is --output DIR`` then fits P-cf's fit on P-is's
extended-pilot draws in ``DIR`` (review M1, :func:`run_paired_is`).  A run checkpoints every key
under ``DIR/checkpoints`` and resumes when rerun into the same ``DIR``; it writes
``<stage>-rows.csv.gz`` (with a ``stage`` column), ``<stage>-failures.csv``,
``<stage>-rows-read.csv`` (:func:`pilot_readings`, one line per row) and ``<stage>-cells.csv``
(per cell, with the step-4 reading over the rows present and each family's designed pass
probability at its pilot readings).  ``--read FILE ...`` recomputes the readings from written
rows and refuses a ``(cell, replicate)`` read twice.  Every thread variable must be 1.  The
committed pilots are in ``tests/studies/blip_projection_pilot/``; the fixed-learner cells'
pilots run locally (about 5 CPU-h with the paired diagnostic), N-sl's on a cloud runner.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from tests.parallel import STUDY_JOBS
from tests.studies import blip_projection as study
from tests.studies import blip_projection_laws as laws
from tests.studies import blip_projection_sizing as sizing
from tests.studies import repeated_sizing
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell, replicate_row
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    bias_role_rule,
    bias_role_verdicts,
    calibration_verdicts,
    finish,
    reported_verdicts,
    simultaneous_coverage_verdicts,
)
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties, recording
from tests.studies.evidence.schema import reported_inference
from tests.studies.evidence.simultaneous import FAMILY as SIMULTANEOUS_FAMILY
from tests.studies.evidence.simultaneous import _judged_row

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
PROPERTY_CELLS = study.property_cells(study.READERS)
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
BIAS_FAMILIES = (study.BIAS,)
REPORTED_FAMILIES = (study.RELATED,)
#: The differential's replicate cap.  At 1,600 a synthetic positive row passes its bias and
#: SE-ratio bands unperturbed (99% half-widths 0.064 SD and 0.046), so a perturbation of the
#: union band or the SE ratio alone can decide a verdict; at 400 every positive row failed its
#: bias clause first and the union band could not be bound.
DIFFERENTIAL_BUDGET: Final[int] = 1_600
#: The scenes whose verdict cells the differential reads: one of each kind of row (P-cf's
#: coefficient and joint rows, D-Q's robustness rows, C-later's term-dropped controls, C-pre's
#: bias controls and the paired SNM-P0 positives).  Every cell of one kind reads one rule.
DIFFERENTIAL_SCENES = ("p_cf", "d_q", "c_later", "c_pre", "p0_paired")
#: The families a pilot fits: each calibration cell's coefficient rows and its joint row.
PILOT_FAMILIES = (study.CALIBRATION, study.JOINT)
#: The gated coefficient rows step 4 reads: the calibration cells' rows less the reporting
#: cells' (P-is).  The sizing keeps its 42 rows, which only makes it conservative.
GATED_CALIBRATION_ROWS = sum(
    1
    for reader in study.READERS
    if reader.family == study.CALIBRATION
    and reader.role == "positive"
    and reader.scene in study.CALIBRATION_SCENES
)
#: The replicates of a key's cell at each stage, before any budget.
STAGE_REPLICATES = {"pilot": sizing.R_PILOT, "extpilot": sizing.R_EXTENDED}

if study.JOINT != SIMULTANEOUS_FAMILY:  # pragma: no cover - a declaration guard
    raise AssertionError("the joint rows must be filed under simultaneous.FAMILY")

_Key = tuple[str, int, int, str]


def _name(reader: study.Reader) -> str:
    return f"{reader.family}/{reader.cell}"


# -------------------------------------------------------------------------------------- rows


def wald_statistic(result: Any, keys: Sequence[str], truths: dict[str, float]) -> float:
    r""":math:`T = (\hat\beta - \beta)^\top \hat V^{-1} (\hat\beta - \beta)` on ``covariance()``."""
    error = np.array([float(result[key].psi) - truths[key] for key in keys])
    covariance = np.asarray(result.covariance(list(keys)), dtype=float)
    return float(error @ np.linalg.solve(covariance, error))


def _row(
    reader: study.Reader,
    results: dict[str, Any],
    bp_fit: str,
    *,
    replicate: int,
    n: int,
    requested: int,
) -> dict[str, Any]:
    alpha = STUDY.margins.alpha
    result = results[reader.fit]
    if reader.kind == "wald":
        statistic = wald_statistic(result, reader.keys, study.scene_truths(reader.scene))
        critical = float(chi2.ppf(1.0 - alpha, len(reader.keys)))
        return _judged_row(
            cell=reader.cell,
            role=reader.role,
            replicate=replicate,
            n=n,
            requested=requested,
            statistic=statistic,
            critical=critical,
            covered=statistic <= critical,
        )
    if reader.kind == "paired":
        # The structural estimate minus the projection on the same draw, read against zero
        # with the projection's own standard error: a reported difference, no verdict.
        structural, projection = result[reader.keys[0]], results[bp_fit][reader.keys[1]]
        difference = float(structural.psi) - float(projection.psi)
        std_error, _, _ = reported_inference(projection)
        covered = abs(difference) <= float(norm.ppf(1.0 - alpha / 2.0)) * std_error
        return {
            "property": reader.family,
            "cell": reader.cell,
            "role": reader.role,
            "replicate": replicate,
            "n": n,
            "requested_replicates": requested,
            "failed_replicates": 0,
            "truth": 0.0,
            "estimate": difference,
            "std_error": std_error,
            "covered": int(covered),
            "rejected": int(not covered),
        }
    return replicate_row(
        property_name=reader.family,
        cell=reader.cell,
        role=reader.role,
        replicate=replicate,
        n=n,
        requested=requested,
        truth=study.reader_truth(reader),
        estimate=result[reader.keys[0]],
        alpha=alpha,
    )


# -------------------------------------------------------------------------------------- plan


@dataclass(frozen=True)
class Plan:
    """The property loop of one record: its rows (``readers``) and its streams (``record``)."""

    record: StudyRecord
    readers: tuple[study.Reader, ...]

    def scenes(self) -> tuple[str, ...]:
        """The scenes the record's rows read, in declaration order."""
        return tuple(dict.fromkeys(reader.scene for reader in self.readers))

    #: False for a diagnostic plan whose rows a pilot stage reads whole.
    pilot_calibration_only: bool = True

    def readers_of(self, scene: str, stage: str) -> tuple[study.Reader, ...]:
        """The rows a key of ``scene`` writes.

        Every row at the declared run, and at a pilot stage every row of a scene outside the
        calibration family (review M4); a calibration scene's pilot writes only its own
        coefficient and joint rows.
        """
        mine = [reader for reader in self.readers if reader.scene == scene]
        if (
            stage != "property"
            and self.pilot_calibration_only
            and scene in study.CALIBRATION_SCENES
        ):
            mine = [
                reader for reader in mine if reader.family in PILOT_FAMILIES and reader.fit == scene
            ]
        return tuple(mine)

    def count(self, scene: str, stage: str, budget: int | None) -> int:
        """The replicates of ``scene`` at ``stage``; ``budget`` caps it for a check."""
        if budget:
            return budget
        if stage == "property":
            return study.SCENES[scene].replicates
        return STAGE_REPLICATES[stage]

    # -- the loop's callables

    def fit_drawn(self, key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
        """The rows of one scene draw: every fit the key's rows read, and every row."""
        name, replicate, budget, stage = key
        scene = study.SCENES[name]
        readers = self.readers_of(name, stage)
        fits = tuple(dict.fromkeys(reader.fit for reader in readers))
        paired = next((f for f in scene.fits if not study.FITS[f].structural), None)
        if any(reader.kind == "paired" for reader in readers) and paired is not None:
            fits = tuple(dict.fromkeys((*fits, paired)))
        seed = study.fit_seed(name, replicate, stage, self.record)
        results = {fit: study.run_fit(study.FITS[fit], scene.law, frame, seed) for fit in fits}
        requested = self.count(name, stage, budget or None)
        errors: dict[str, float] = {}
        if scene.law == "N":
            # Law N's fits record their nuisance errors beside every row (review M3).
            errors = study.nuisance_errors(next(iter(results.values())), frame)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return [
                {
                    **_row(
                        reader,
                        results,
                        paired or "",
                        replicate=replicate,
                        n=scene.n,
                        requested=requested,
                    ),
                    **errors,
                }
                for reader in readers
            ]

    def draw(self, key: _Key) -> pd.DataFrame:
        """The sample a key fits, a function of the key alone."""
        name, replicate, _, stage = key
        return study.draw(name, replicate, stage, self.record)

    def cells_of(self, key: _Key) -> list[str]:
        """The ``family/cell`` names the key's rows fill."""
        return [_name(reader) for reader in self.readers_of(key[0], key[3])]

    @staticmethod
    def cell_of(key: _Key) -> str:
        """The fit set whose leading replicates the systematic-failure prefix reads."""
        return f"scene/{key[0]}"

    @staticmethod
    def replicate_of(key: _Key) -> int:
        return key[1]

    # -- keys

    def payloads(
        self,
        budget: int | None = None,
        start: int = 0,
        *,
        stage: str = "property",
        scenes: Iterable[str] | None = None,
    ) -> list[_Key]:
        """Every key of ``scenes`` (the record's by default) at ``stage``."""
        chosen = self.scenes() if scenes is None else tuple(scenes)
        if stage != "property":
            chosen = tuple(s for s in chosen if self.readers_of(s, stage))
        return [
            (scene, replicate, budget or 0, stage)
            for scene in chosen
            for replicate in range(start, start + self.count(scene, stage, budget))
        ]

    def shard_payloads(self, shard: tuple[int, int], budget: int | None = None) -> list[_Key]:
        """Shard ``(index, total)`` of the run: the ``index``-th contiguous replicate block of
        every scene, so each shard carries its share of every cost.

        Raises
        ------
        ValueError
            When ``shard`` is not one of ``1/k`` to ``k/k``.
        """
        index, total = shard
        if not 1 <= index <= total:
            raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
        out = []
        for key in self.payloads(budget):
            count = self.count(key[0], "property", budget)
            if key[1] * total // count == index - 1:
                out.append(key)
        return out

    def shard_checkpoints(
        self, shard: tuple[int, int] | None, budget: int | None = None
    ) -> list[tuple[str, str, int]]:
        """The ``(label, cell, replicate)`` of every property checkpoint of one shard, or the run."""
        keys = self.payloads(budget) if shard is None else self.shard_payloads(shard, budget)
        return [("properties", self.cell_of(key), self.replicate_of(key)) for key in keys]

    def fit(
        self,
        keys: Sequence[_Key],
        n_jobs: int,
        *,
        label: str = "properties",
        checkpoint: Path | str | None = "ambient",
    ) -> pd.DataFrame:
        """Fit ``keys`` through the property loop and return their rows in published order."""
        values = (
            fit_properties(
                keys,
                self.fit_drawn,
                cells_of=self.cells_of,
                cell_of=self.cell_of,
                replicate_of=self.replicate_of,
                n_jobs=n_jobs,
                label=label,
                draw=self.draw,
                checkpoint=checkpoint,  # type: ignore[arg-type]
            )
            if keys
            else []
        )
        rows = pd.DataFrame([row for value in values for row in value])
        return rows.reindex(columns=[*REPLICATE_COLUMNS, *study.NUISANCE_COLUMNS]).sort_values(
            ["property", "cell", "replicate"], ignore_index=True
        )

    # -- declaration and verdicts

    def declared_cells(self) -> tuple[PropertyCell, ...]:
        return study.declared_cells(self.readers, self.record)

    def differential_cells(self) -> frozenset[str]:
        """The ``family/cell`` names the property differential reads: every verdict cell."""
        return frozenset(
            _name(reader)
            for reader in self.readers
            if reader.role != property_verdicts.DIAGNOSTIC_ROLE
        )

    def summarize(self, rows: pd.DataFrame, record: StudyRecord) -> pd.DataFrame:
        """The shared verdicts, each family read by the rule its role answers to.

        ``record`` is the module's ``STUDY`` read at the call, not :attr:`record`: the property
        differential swaps the module attribute for a copy with fewer bootstrap replicates
        (``property_failures.reduced``), and the summary must read the copy its rules read.
        """
        margins = record.margins
        summary, rates = apply_shared_verdicts(
            rows, record, rate_labels=(), extra_columns=study.NUISANCE_COLUMNS
        )
        present = [column for column in study.NUISANCE_COLUMNS if column in rows.columns]
        if present:
            # Each learned cell publishes its mean nuisance errors beside its verdict, so a red
            # row reads against them (review M3).
            means = rows.groupby(["property", "cell"])[present].mean()
            for index in summary.index:
                key = (summary.loc[index, "property"], summary.loc[index, "cell"])
                if key in means.index:
                    for column in present:
                        summary.loc[index, column] = means.loc[key, column]
        calibration_verdicts(summary, margins=margins, positive_suffix=study.CALIBRATION_SCENES)
        simultaneous_coverage_verdicts(summary, margins=margins)
        families = set(summary["property"])
        bias = [family for family in BIAS_FAMILIES if family in families]
        if bias:
            bias_role_verdicts(summary, families=bias)
        reported = [family for family in REPORTED_FAMILIES if family in families]
        if reported:
            reported_verdicts(summary, families=reported)
        return finish(summary, rates)


PLAN = Plan(STUDY, study.READERS)


# ------------------------------------------------------------------- the module's contract


def fit_drawn(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    return PLAN.fit_drawn(key, frame)


def cells_of(key: _Key) -> list[str]:
    return PLAN.cells_of(key)


def cell_of(key: _Key) -> str:
    return PLAN.cell_of(key)


def replicate_of(key: _Key) -> int:
    return PLAN.replicate_of(key)


def payloads(budget: int | None = None, start: int = 0) -> list[_Key]:
    return PLAN.payloads(budget, start)


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each cell for a pre-run check."""
    return PLAN.fit(PLAN.payloads(budget), n_jobs)


def shard_payloads(shard: tuple[int, int], budget: int | None = None) -> list[_Key]:
    return PLAN.shard_payloads(shard, budget)


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    """Fit one shard's property replications (:func:`shard_payloads`), for a split run."""
    return PLAN.fit(PLAN.shard_payloads(shard, budget), n_jobs)


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    return PLAN.shard_checkpoints(shard, budget)


def smoke_keys(draws: int, start: int = 0) -> list[_Key]:
    """Keys of a smoke on replicate ids ``start`` to ``start + draws - 1`` of every scene."""
    return PLAN.payloads(draws, start)


def fit_keys(keys: Sequence[_Key]) -> list[list[dict[str, Any]]]:
    """Fit keys in this process, for a smoke outside the driver."""
    return [PLAN.fit_drawn(key, PLAN.draw(key)) for key in keys]


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every sampled cell, with its role, estimand, size and replicate count."""
    return PLAN.declared_cells()


def differential_cells() -> frozenset[str]:
    """The verdict cells of :data:`DIFFERENTIAL_SCENES`, which the property differential reads."""
    return frozenset(
        _name(reader)
        for reader in study.READERS
        if reader.scene in DIFFERENTIAL_SCENES
        and reader.role != property_verdicts.DIAGNOSTIC_ROLE
        and _name(reader) in PLAN.differential_cells()
    )


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The shared verdicts and the study's bias and reported families."""
    return PLAN.summarize(rows, STUDY)


#: The failure accounting's declared rules.  The calibration, joint and robustness families
#: read the shared rules (:data:`~tests.studies.evidence.property_verdicts.FAMILY_RULES`); the
#: structural comparison is diagnostic and carries none.
PROPERTY_RULES = (bias_role_rule(BIAS_FAMILIES),)


# ------------------------------------------------------------------------------------ pilots


def _delta_se(theta: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Step 3's SE of each row's :math:`\\hat r`: ``sd(psi) / sqrt(R)`` (ddof 1)."""
    psi = sizing.ratio_influence(theta, se)
    return np.asarray(psi.std(0, ddof=1) / np.sqrt(theta.shape[0]))


#: The rows of P-cf's fit on P-is's extended-pilot draws, with P-is's folds seed (review M1):
#: the same draw read by the in-sample and the cross-fitted curve, a diagnostic of P-is alone.
PAIRED_IS = "paired_fit_diagnostic"
PAIRED_READERS: tuple[study.Reader, ...] = tuple(
    study.Reader(
        PAIRED_IS, f"{study.label_of(k)}__p_cf_on_p_is", "diagnostic", "p_is", "p_cf", (k,)
    )
    for k in study.keys_of("p_is")
)
PAIRED_PLAN = Plan(STUDY, PAIRED_READERS, pilot_calibration_only=False)
_READER_OF = {reader.cell: reader for reader in (*study.READERS, *PAIRED_READERS)}


def _row_kind(reader: study.Reader) -> str:
    """How a pilot reads a row: what its declared rule asks of it."""
    if reader.family == study.JOINT:
        return "joint"
    if reader.role == property_verdicts.DIAGNOSTIC_ROLE:
        return "diagnostic"
    if reader.family == study.CALIBRATION:
        return "calibration" if reader.role == "positive" else "se_control"
    if reader.family == study.ROBUSTNESS:
        return "robustness"
    return "bias_positive" if reader.role == "positive" else "bias_control"


def _designed_pass(kind: str, replicates: int, bias: float, ratio: float) -> float:
    """A gated non-calibration row's pass probability at its declared R, at its pilot reading.

    The plug-in of step 1 carried to the rows the calibration plug-in does not read (review
    M4): a positive bias row's 99% interval inside the margin, a bias control's clear of it, a
    term-dropped control's SE-ratio interval below the band.  The robustness rows' union band
    (0.1, 10) is not a factor: a pilot ratio near 1 passes it with probability 1.
    """
    margins = STUDY.margins
    if kind in ("robustness", "bias_positive"):
        return float(repeated_sizing.bias_equivalent_probability(margins, bias, replicates))
    if kind == "bias_control":
        return repeated_sizing.bias_discriminated_probability(margins, bias, replicates)
    if kind == "se_control":
        return repeated_sizing.calibration_control_probability(margins, replicates, ratio)
    return float("nan")


#: The size rule (re-review 2 major 2, fixed 2026-11-30 before the declaration): a row whose
#: empirical SD exceeds its exact efficient SD by more than this many Monte Carlo SEs ...
SIZE_RULE_EXCESS_SE = 3.0
#: ... while its SE ratio (mean reported SE over the empirical SD) is below this.
SIZE_RULE_SE_RATIO = 0.98


def size_rule(rows: pd.DataFrame) -> pd.DataFrame:
    r"""The exact-EIF check of every finite-law coefficient row of ``rows``, and the size rule.

    For each row: the mean reported SE and the empirical SD (ddof 1) over the exact efficient
    SD :math:`\sigma/\sqrt n` (``laws.efficient_sd``), the SE ratio, and the SD excess in Monte
    Carlo SEs, :math:`(s/\sigma_n - 1) / (s/\sigma_n / \sqrt{2(R - 1)})`.  ``flagged`` is the
    finite-sample signature of V-cf's joint stop: an SD excess above
    :data:`SIZE_RULE_EXCESS_SE` that the reported SE does not carry (SE ratio below
    :data:`SIZE_RULE_SE_RATIO`).  A calibration cell with a flagged row is declared at the
    smallest size at which a 2,000-draw size diagnostic flags none (plan 5.3).  Law N has no
    finite exact curve and is skipped, as are the joint rows.
    """
    out = []
    coefficient = rows.loc[~rows["cell"].str.endswith("__joint_wald")]
    for cell, group in coefficient.groupby("cell", sort=False):
        label, scene = cell.split("__")
        law_name = study.SCENES[scene].law
        if law_name == "N":
            continue
        nodes = study.FITS[scene].nodes or sorted(laws.law(law_name).features)
        efficient = {
            study.label_of(name): value
            for node in nodes
            for name, value in zip(
                laws.finite_names(law_name, (node,)), laws.efficient_sd(law_name, node), strict=True
            )
        }
        n = int(group["n"].iloc[0])
        sigma = efficient[label] / np.sqrt(n)
        sd = float(group["estimate"].std(ddof=1))
        se = float(group["std_error"].mean())
        ratio = sd / sigma
        excess = (ratio - 1.0) / (ratio / np.sqrt(2.0 * (len(group) - 1)))
        out.append(
            {
                "cell": cell,
                "scene": scene,
                "n": n,
                "replicates": len(group),
                "se_over_efficient": se / sigma,
                "sd_over_efficient": ratio,
                "se_ratio": se / sd,
                "sd_excess_mc_se": excess,
                "flagged": bool(excess > SIZE_RULE_EXCESS_SE and se / sd < SIZE_RULE_SE_RATIO),
            }
        )
    return pd.DataFrame(out)


def pilot_readings(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Steps 1, 3 and 4 of plan 5.4 on pilot rows: per row, per cell, and the stops.

    Per estimate row: the SE ratio :math:`\\hat r` (mean SE over the empirical SD), the
    standardized bias, the coverage with its exact 99% interval, :math:`\\hat c_j` (the mean
    squared delta-method influence of :math:`\\hat r`), and step 3's legs at
    :data:`~tests.studies.blip_projection_sizing.CONFIRMATION_LEVEL`.  Per joint row: the
    coverage and its legs.  A gated row outside the calibration family carries its designed
    pass probability at its declared R, read at its pilot bias or SE ratio
    (:func:`_designed_pass`).  Per cell: step 1's plug-in pass probability at R = 4,400 and
    whether it is below 0.90 (an extension; every cell is extended in any case), or the product
    of its rows' designed pass probabilities.  The stops of step 4 read the calibration rows
    of every cell present, paired by replicate index; with fewer than the 42 rows they are a
    partial reading and say so.  ``stops["family_pass"]`` is each family's plug-in product
    over the rows present.

    Raises
    ------
    ValueError
        When a ``(cell, replicate)`` appears twice: rows of two stages, or one stage read
        twice, read together.
    """
    duplicated = rows.duplicated(["property", "cell", "replicate"])
    if duplicated.any():
        first = rows.loc[duplicated, ["cell", "replicate"]].iloc[0].tolist()
        raise ValueError(
            f"{int(duplicated.sum())} rows repeat a (cell, replicate), first {first}: read "
            "each stage's rows on their own"
        )
    level = sizing.CONFIRMATION_LEVEL
    z = float(norm.ppf(0.5 + level / 2.0))
    margins = STUDY.margins
    out = []
    pivots: dict[str, pd.DataFrame] = {}
    for (family, cell), group in rows.groupby(["property", "cell"], sort=False):
        group = group.sort_values("replicate")
        reader = _READER_OF[str(cell)]
        kind = _row_kind(reader)
        count = len(group)
        covered = int(group["covered"].sum())
        coverage99 = clopper_pearson(covered, count, confidence_level=margins.confidence_level)
        coverage_leg = clopper_pearson(covered, count, confidence_level=level)
        line: dict[str, Any] = {
            "property": family,
            "cell": cell,
            "scene": reader.scene,
            "kind": kind,
            "replicates": count,
            "declared_replicates": study.SCENES[reader.scene].replicates,
            "coverage": covered / count,
            "coverage_ci_lower": coverage99.low,
            "coverage_ci_upper": coverage99.high,
            "coverage_confirmed": not coverage_leg.low <= 1.0 - margins.alpha <= coverage_leg.high,
        }
        if kind != "joint":
            theta = group["estimate"].to_numpy(float)[:, None]
            se = group["std_error"].to_numpy(float)[:, None]
            sd = float(theta.std(ddof=1))
            ratio = float(se.mean()) / sd
            delta = float(_delta_se(theta, se)[0])
            bias = float((theta.mean() - group["truth"].iloc[0]) / sd)
            line.update(
                se_ratio=ratio,
                standardized_bias=bias,
                standardized_bias_se=1.0 / np.sqrt(count),
                # Step 3's leg for a bias: is the pilot's bias distinguishable from zero?  The
                # plug-in pass at R = 4,400 reads a 400-draw bias whose own SE is 0.05 SD,
                # half the margin, so a low plug-in alone is not a finding.
                bias_confirmed=bool(abs(bias) * np.sqrt(count) > z),
                c_hat=float((sizing.ratio_influence(theta, se) ** 2).mean()),
                se_ratio_delta_se=delta,
                ratio_confirmed=not ratio - z * delta <= 1.0 <= ratio + z * delta,
                designed_pass=_designed_pass(kind, line["declared_replicates"], bias, ratio),
            )
            if kind == "calibration" and reader.scene in study.CALIBRATION_SCENES:
                pivots[str(cell)] = group.set_index("replicate")[["estimate", "std_error"]]
        out.append(line)
    readings = pd.DataFrame(out)
    cells = []
    for scene in dict.fromkeys(readings["scene"]):
        mine = readings.loc[readings["scene"] == scene]
        coefficient = mine.loc[mine["kind"] == "calibration"]
        joint = mine.loc[mine["kind"] == "joint"]
        line = {
            "scene": scene,
            "replicates": int(mine["replicates"].min()),
            "rows": len(mine),
            "max_abs_standardized_bias": float(mine["standardized_bias"].abs().max()),
        }
        if len(coefficient):
            plug_in = sizing.plug_in_cell_pass(sizing.R_CAL, coefficient["se_ratio"].to_numpy())
            joint_half = (
                sizing.joint_half(sizing.R_CAL, float(joint["coverage"].iloc[0]))
                if len(joint)
                else float("nan")
            )
            line.update(
                min_se_ratio=float(coefficient["se_ratio"].min()),
                max_se_ratio=float(coefficient["se_ratio"].max()),
                min_coverage=float(coefficient["coverage"].min()),
                joint_coverage=float(joint["coverage"].iloc[0]) if len(joint) else float("nan"),
                plug_in=plug_in,
                plug_in_with_joint=plug_in * joint_half,
                below_extend=plug_in < sizing.PLUGIN_EXTEND,
                confirmed_legs=int(
                    mine["coverage_confirmed"].sum() + coefficient["ratio_confirmed"].sum()
                ),
            )
        gated = mine["designed_pass"].dropna() if "designed_pass" in mine else pd.Series()
        if len(gated):
            line["designed_pass"] = float(gated.prod())
            line["min_se_ratio"] = float(mine["se_ratio"].min())
            line["max_se_ratio"] = float(mine["se_ratio"].max())
        cells.append(line)
    cells_frame = pd.DataFrame(cells)
    stops: dict[str, Any] = {"rows": len(pivots), "of": GATED_CALIBRATION_ROWS}
    if pivots:
        common = sorted(set.intersection(*(set(p.index) for p in pivots.values())))
        theta = np.column_stack([pivots[c].loc[common, "estimate"] for c in pivots])
        se = np.column_stack([pivots[c].loc[common, "std_error"] for c in pivots])
        c_hat, lower, per_row, pooled, by_row = sizing.stop_rule(theta, se)
        stops.update(
            paired_replicates=len(common),
            c_hat=c_hat,
            c_hat_lower=lower,
            max_c_j=float(per_row.max()),
            pooled_stop=pooled,
            row_stop=by_row,
            partial=len(pivots) < GATED_CALIBRATION_ROWS,
        )
    family_pass: dict[str, float] = {}
    if "plug_in_with_joint" in cells_frame:
        calibration = cells_frame["plug_in_with_joint"].dropna()
        if len(calibration):
            family_pass["calibration_and_joint"] = float(calibration.prod())
    if "designed_pass" in readings:
        for kind, group in readings.dropna(subset=["designed_pass"]).groupby("kind"):
            family_pass[str(kind)] = float(group["designed_pass"].prod())
    stops["family_pass"] = family_pass
    return readings, cells_frame, stops


def paired_is_readings(rows: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    """Review M1: P-is against P-cf's fit of the same draws, per coefficient row.

    ``rows`` holds P-is's extended-pilot rows and ``paired`` the ``p_cf_on_p_is`` rows.  Per
    coefficient: the ratio of mean SEs (in-sample over cross-fitted), the ratio of the SDs of
    the two estimates, their correlation, each curve's SE ratio against P-is's own SD and
    against the efficient SD, and the mean paired difference of the estimates in units of the
    efficient SD.  The cross-fitted fit's SE on the in-sample fit's draw is the variance of
    the cross-fitted residual curve: the same projection and weights, each residual read off
    a nuisance fit that did not see its observation.
    """
    efficient = np.concatenate([laws.efficient_sd("P", node) for node in (1, 2)]) / np.sqrt(study.N)
    keys = study.keys_of("p_is")
    out = []
    for index, key in enumerate(keys):
        label = study.label_of(key)
        own = rows.loc[rows["cell"] == f"{label}__p_is"].set_index("replicate")
        other = paired.loc[paired["cell"] == f"{label}__p_cf_on_p_is"].set_index("replicate")
        common = own.index.intersection(other.index)
        a, b = own.loc[common], other.loc[common]
        sd_is = float(a["estimate"].std(ddof=1))
        sd_cf = float(b["estimate"].std(ddof=1))
        out.append(
            {
                "coefficient": key,
                "replicates": len(common),
                "se_is_over_se_cf": float(a["std_error"].mean() / b["std_error"].mean()),
                "se_is_over_se_cf_q05": float((a["std_error"] / b["std_error"]).quantile(0.05)),
                "se_is_over_se_cf_q95": float((a["std_error"] / b["std_error"]).quantile(0.95)),
                "sd_is_over_sd_cf": sd_is / sd_cf,
                "estimate_correlation": float(np.corrcoef(a["estimate"], b["estimate"])[0, 1]),
                "se_is_over_sd_is": float(a["std_error"].mean()) / sd_is,
                "se_cf_over_sd_is": float(b["std_error"].mean()) / sd_is,
                "se_is_over_efficient": float(a["std_error"].mean()) / efficient[index],
                "se_cf_over_efficient": float(b["std_error"].mean()) / efficient[index],
                "sd_is_over_efficient": sd_is / efficient[index],
                "mean_difference_efficient_sd": float(
                    (a["estimate"] - b["estimate"]).mean() / efficient[index]
                ),
            }
        )
    return pd.DataFrame(out)


def _head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - outside a checkout
        return "unknown"


def _pilot_scenes(stage: str, scenes: Sequence[str] | None) -> tuple[str, ...]:
    """The scenes a pilot stage fits: any declared scene at ``pilot``; at ``extpilot`` the
    calibration cells and the robustness cells D-* (re-review 2 minor 4, reported only).

    Raises
    ------
    ValueError
        When ``stage`` is not a pilot stage or a scene is not one the stage reads.
    """
    if stage not in STAGE_REPLICATES:
        raise ValueError(f"no pilot stage {stage!r}; expected one of {sorted(STAGE_REPLICATES)}")
    allowed = PLAN.scenes() if stage == "pilot" else (*study.CALIBRATION_SCENES, *study.WITNESSED)
    default = study.CALIBRATION_SCENES
    chosen = default if scenes is None else tuple(scenes)
    unknown = sorted(set(chosen) - set(allowed))
    if unknown:
        raise ValueError(f"the {stage} stage does not read {unknown}; it reads {list(allowed)}")
    return chosen


def _write_run(output: Path, name: str, payload: dict[str, Any]) -> None:
    (output / f"{name}-run.json").write_text(
        json.dumps(
            {
                **payload,
                "head": _head(),
                "python": platform.python_version(),
                "n_learners": study.N_LEARNERS,
                "learned_folds": study.LEARNED_FOLDS,
            },
            indent=1,
            default=float,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_rows(rows: pd.DataFrame, path: Path) -> None:
    rows.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})


def pilot_keys(
    stage: str, scenes: Sequence[str], replicates: tuple[int, int] | None = None
) -> list[_Key]:
    """The keys of a pilot stage's ``scenes``, kept to ``first <= r < stop`` when given."""
    keys = PLAN.payloads(stage=stage, scenes=scenes)
    if replicates is None:
        return keys
    first, stop = replicates
    if not 0 <= first < stop:
        raise ValueError(f"--replicates needs 0 <= FIRST < STOP, got {first} {stop}")
    return [key for key in keys if first <= key[1] < stop]


def run_pilot(
    stage: str,
    output: Path,
    *,
    scenes: Sequence[str] | None = None,
    n_jobs: int = STUDY_JOBS,
    replicates: tuple[int, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit a pilot stage into ``output``, resuming from its checkpoints, and read it.

    ``replicates`` ``(first, stop)`` keeps the replicates ``first <= r < stop`` of each scene,
    so a pilot splits across runners by replicate range; ``--read`` of every part's rows file
    then reads the whole pilot, and refuses a replicate two parts both fitted.

    The written rows carry a ``stage`` column, and :func:`pilot_readings` refuses a
    ``(cell, replicate)`` read twice (review minor 4).  ``output`` names the run: rows of
    another set of scenes written there replace the first set's files, so each set of
    scenes takes a directory of its own.
    """
    chosen = _pilot_scenes(stage, scenes)
    output.mkdir(parents=True, exist_ok=True)
    keys = pilot_keys(stage, chosen, replicates)
    started = time.perf_counter()
    with recording(STUDY.implementation, witness=PROPERTY_WITNESS) as recorded:
        rows = PLAN.fit(
            keys, n_jobs, label=f"properties/{stage}", checkpoint=output / "checkpoints"
        )
    seconds = time.perf_counter() - started
    rows.insert(0, "stage", stage)
    _write_rows(rows, output / f"{stage}-rows.csv.gz")
    failures = recorded.failures
    if failures is not None and len(failures):
        failures.to_csv(output / f"{stage}-failures.csv", index=False)
    readings, cells, stops = pilot_readings(rows)
    readings.to_csv(output / f"{stage}-rows-read.csv", index=False)
    cells.to_csv(output / f"{stage}-cells.csv", index=False)
    _write_run(
        output,
        stage,
        {
            "stage": stage,
            "scenes": list(chosen),
            "keys": len(keys),
            "replicates": None if replicates is None else list(replicates),
            "failed_keys": 0 if failures is None else len(failures),
            "jobs": n_jobs,
            "seconds": round(seconds, 1),
            "stops": stops,
        },
    )
    return readings, cells, stops


def run_paired_is(output: Path, *, n_jobs: int = STUDY_JOBS) -> pd.DataFrame:
    """Review M1: fit P-cf on P-is's extended-pilot draws and read the pair.

    ``output`` is the extended pilot's directory: the run reads its ``extpilot-rows.csv.gz``
    and writes ``paired-is-rows.csv.gz``, ``paired-is.csv`` (:func:`paired_is_readings`) and
    ``paired-is-run.json``, checkpointing under its own label beside the pilot's.
    """
    rows = pd.read_csv(output / "extpilot-rows.csv.gz")
    keys = PAIRED_PLAN.payloads(stage="extpilot", scenes=("p_is",))
    started = time.perf_counter()
    with recording(STUDY.implementation, witness=PROPERTY_WITNESS) as recorded:
        paired = PAIRED_PLAN.fit(
            keys,
            n_jobs,
            label="properties/extpilot/p_cf_on_p_is",
            checkpoint=output / "checkpoints",
        )
    seconds = time.perf_counter() - started
    paired.insert(0, "stage", "extpilot")
    _write_rows(paired, output / "paired-is-rows.csv.gz")
    readings = paired_is_readings(rows, paired)
    readings.to_csv(output / "paired-is.csv", index=False)
    failures = recorded.failures
    _write_run(
        output,
        "paired-is",
        {
            "stage": "extpilot",
            "scenes": ["p_is"],
            "fit": "p_cf",
            "keys": len(keys),
            "failed_keys": 0 if failures is None else len(failures),
            "jobs": n_jobs,
            "seconds": round(seconds, 1),
        },
    )
    return readings


def _oracle_row(replicate: int) -> list[dict[str, Any]]:
    """N-sl's extended-pilot draw ``replicate`` refitted with law N's exact nuisances."""
    frame = study.draw("n_sl", replicate, "extpilot")
    seed = study.fit_seed("n_sl", replicate, "extpilot")
    result = study.run_oracle_fit(frame, seed)
    readers = PLAN.readers_of("n_sl", "extpilot")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [
            _row(reader, {"n_sl": result}, "", replicate=replicate, n=study.N, requested=0)
            for reader in readers
        ]


def oracle_readings(learned: pd.DataFrame, oracle: pd.DataFrame) -> pd.DataFrame:
    """Plan 5.5: N-sl's rows against the oracle's on the same draws and folds, per row.

    Per coefficient: each fit's SE ratio (mean SE over its SD) and standardized bias (in its
    own SD), the oracle's SD over N-sl's, the mean of N-sl's SE over the oracle's, and the
    correlation of the two estimates; the joint row's coverage for both.
    """
    out = []
    for cell, mine in learned.groupby("cell", sort=False):
        theirs = oracle.loc[oracle["cell"] == cell].set_index("replicate")
        mine = mine.set_index("replicate").loc[theirs.index]
        row: dict[str, Any] = {"cell": cell, "replicates": len(mine)}
        if cell.endswith("__joint_wald"):
            row |= {
                "coverage_learned": mine["covered"].mean(),
                "coverage_oracle": theirs["covered"].mean(),
            }
        else:
            for name, part in (("learned", mine), ("oracle", theirs)):
                sd = float(part["estimate"].std(ddof=1))
                row[f"se_ratio_{name}"] = float(part["std_error"].mean()) / sd
                row[f"bias_sd_{name}"] = float((part["estimate"] - part["truth"]).mean()) / sd
                row[f"coverage_{name}"] = float(part["covered"].mean())
            row["sd_oracle_over_learned"] = float(
                theirs["estimate"].std(ddof=1) / mine["estimate"].std(ddof=1)
            )
            row["se_learned_over_oracle"] = float((mine["std_error"] / theirs["std_error"]).mean())
            row["correlation"] = float(np.corrcoef(mine["estimate"], theirs["estimate"])[0, 1])
        out.append(row)
    return pd.DataFrame(out)


def run_oracle(learned_rows: Path, output: Path, *, n_jobs: int = STUDY_JOBS) -> pd.DataFrame:
    """Plan 5.5's paired oracle diagnostic of N-sl, on its 2,000 extended-pilot draws.

    Writes ``output/oracle-rows.csv.gz``, ``oracle.csv`` (:func:`oracle_readings` against
    ``learned_rows``) and ``oracle-run.json``.
    """
    from joblib import Parallel, delayed

    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    values = Parallel(n_jobs=n_jobs)(
        delayed(_oracle_row)(replicate) for replicate in range(STAGE_REPLICATES["extpilot"])
    )
    seconds = time.perf_counter() - started
    rows = pd.DataFrame([row for value in values for row in value])
    rows.insert(0, "stage", "oracle")
    _write_rows(rows, output / "oracle-rows.csv.gz")
    readings = oracle_readings(pd.read_csv(learned_rows), rows)
    readings.to_csv(output / "oracle.csv", index=False)
    _write_run(
        output,
        "oracle",
        {
            "stage": "extpilot",
            "scene": "n_sl",
            "fit": "law_n_oracle",
            "jobs": n_jobs,
            "seconds": round(seconds, 1),
        },
    )
    return readings


def _size_row(scene: str, n: int, replicate: int) -> list[dict[str, Any]]:
    from tests.studies.evidence.seeds import stream_seed

    spec = study.SCENES[scene]
    label = f"{scene}_n{n}"
    frame = laws.draw(spec.law, n, stream_seed(STUDY, "vdiag_sample", label, replicate))
    seed = stream_seed(STUDY, "vdiag_fit", label, replicate)
    results = {scene: study.run_fit(study.FITS[scene], spec.law, frame, seed)}
    readers = PLAN.readers_of(scene, "pilot")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [
            _row(reader, results, "", replicate=replicate, n=n, requested=0) for reader in readers
        ]


def run_size_diagnostic(
    scene: str, n: int, draws: int, output: Path, *, n_jobs: int = STUDY_JOBS
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """A calibration cell's coefficient and joint rows at another ``n``: a diagnostic only.

    Each draw is ``stream_seed(STUDY, "vdiag_sample", f"{scene}_n{n}", r)`` and its folds the
    ``"vdiag_fit"`` label, a stream no declared stage reads.  Written to
    ``output/<scene>-n<n>-*``; the readings are :func:`pilot_readings`'.
    """
    from joblib import Parallel, delayed

    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    values = Parallel(n_jobs=n_jobs)(
        delayed(_size_row)(scene, n, replicate) for replicate in range(draws)
    )
    seconds = time.perf_counter() - started
    rows = pd.DataFrame([row for value in values for row in value])
    rows.insert(0, "stage", "vdiag")
    stem = f"{scene}-n{n}"
    _write_rows(rows, output / f"{stem}-rows.csv.gz")
    readings, cells, stops = pilot_readings(rows)
    readings.to_csv(output / f"{stem}-rows-read.csv", index=False)
    cells.to_csv(output / f"{stem}-cells.csv", index=False)
    _write_run(
        output,
        stem,
        {
            "stage": "vdiag",
            "scene": scene,
            "n": n,
            "draws": draws,
            "jobs": n_jobs,
            "seconds": round(seconds, 1),
        },
    )
    return readings, cells, stops


_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pilots of study blip-projection (plan 5.4).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", choices=sorted(STAGE_REPLICATES))
    group.add_argument("--read", nargs="+", type=Path, help="rows files to read")
    group.add_argument(
        "--paired-is", action="store_true", help="fit P-cf on P-is's extended-pilot draws"
    )
    group.add_argument(
        "--oracle",
        type=Path,
        metavar="LEARNED_ROWS",
        help="refit N-sl's extended-pilot draws with law N's exact nuisances (plan 5.5)",
    )
    group.add_argument(
        "--size-diagnostic",
        nargs=3,
        metavar=("SCENE", "N", "DRAWS"),
        help="fit a calibration cell at another n on the vdiag stream",
    )
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument(
        "--replicates",
        nargs=2,
        type=int,
        metavar=("FIRST", "STOP"),
        default=None,
        help="with --pilot, fit only replicates FIRST <= r < STOP of each scene",
    )
    parser.add_argument("--jobs", type=int, default=STUDY_JOBS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.read:
        rows = pd.concat([pd.read_csv(path) for path in args.read], ignore_index=True)
        readings, cells, stops = pilot_readings(rows)
    else:
        if args.output is None:
            raise SystemExit("a pilot needs --output, the directory it checkpoints and writes into")
        unset = [name for name in _THREAD_VARIABLES if os.environ.get(name) != "1"]
        if unset:
            raise SystemExit(f"set {', '.join(unset)} to 1 before a pilot")
        if args.size_diagnostic:
            chosen = [args.size_diagnostic[0]]
        elif args.paired_is or args.oracle:
            chosen = []
        else:
            chosen = list(args.scenes or study.CALIBRATION_SCENES)
        if any(study.SCENES[scene].law == "N" for scene in chosen):
            study.require_study_extra()
        if args.size_diagnostic:
            scene, n, draws = args.size_diagnostic
            readings, cells, stops = run_size_diagnostic(
                scene, int(n), int(draws), args.output, n_jobs=args.jobs
            )
        elif args.paired_is:
            with pd.option_context("display.width", 250, "display.max_columns", 30):
                print(run_paired_is(args.output, n_jobs=args.jobs).to_string())
            return
        elif args.oracle:
            with pd.option_context("display.width", 250, "display.max_columns", 30):
                print(run_oracle(args.oracle, args.output, n_jobs=args.jobs).to_string())
            return
        else:
            readings, cells, stops = run_pilot(
                args.pilot,
                args.output,
                scenes=args.scenes,
                n_jobs=args.jobs,
                replicates=None if args.replicates is None else tuple(args.replicates),
            )
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(readings.to_string())
        print(cells.to_string())
    print(json.dumps(stops, indent=1, default=float))
    sys.stdout.flush()


__all__ = [
    "DIFFERENTIAL_BUDGET",
    "FAILURE_BOUND",
    "PAIRED_PLAN",
    "PAIRED_READERS",
    "PLAN",
    "PROPERTY_CELLS",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "Plan",
    "declared_cells",
    "differential_cells",
    "fit_keys",
    "generate_property_rows",
    "generate_shard_rows",
    "paired_is_readings",
    "pilot_readings",
    "run_paired_is",
    "run_pilot",
    "shard_checkpoints",
    "shard_payloads",
    "smoke_keys",
    "summarize_properties",
]

if __name__ == "__main__":
    _main()
