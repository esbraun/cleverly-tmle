r"""Property rows, verdicts and pilots of ``blip-projection`` (X99, plan rev 6.3, 5.3-5.5).

The tables :data:`~tests.studies.blip_projection.SCENES` and
:data:`~tests.studies.blip_projection.READERS` are the one list of what a stream draws, what it
fits and what each row reads.  :class:`Plan` turns them into the property loop of one record:
this study's, or the ladder's (:mod:`tests.studies.blip_projection_ladder_properties`).

=========================  ======================================================================
family                     cells and rule
=========================  ======================================================================
``interval_calibration``   the 42 coefficient rows of P-cf, P-is, Q-cf, K-cf, S-cf, V-cf and N-sl:
                           the shipped rule, the 99% SE-ratio interval inside [0.93, 1.07] and
                           the exact 99% coverage interval inside [0.92, 0.98].  C-later's three
                           ``term_dropped_control`` rows: the SE-ratio interval below 0.93.
                           SNM-S's seven rows: reported (diagnostic)
``simultaneous_coverage``  one joint Wald row per calibration cell, :math:`T \le \chi^2_{df,0.95}`
                           with :math:`T` on the reported ``covariance()``: the exact coverage
                           interval inside [0.92, 0.98]
``double_robustness``      D-Q, D-g, D-pi, D-R: the 99% bias interval inside 0.10 SD, and the SE
                           ratio in the union band (0.1, 10)
``bias``                   C-pre, C-V, C-untargeted (controls): the bias interval beyond 0.10 SD;
                           SNM-P0's paired ``BlipProjection`` rows (positive): inside it
``structural_comparison``  SNM-S paired against S-cf, and SNM-P0 against the structural limit:
                           reported, no verdict
=========================  ======================================================================

**Streams.**  A key is ``(scene, replicate, budget, stage)``.  Its draw is
``stream_seed(record, f"{stage}_sample", scene, replicate)`` and its folds
``stream_seed(record, f"{stage}_fit", scene, replicate)``; every fit of a scene's draw shares the
folds seed.  A replicate that raises is not redrawn; it costs every cell of its scene one
replicate, judged at :data:`FAILURE_BOUND`.

**Pilots** (plan 5.4).  ``python -m tests.studies.blip_projection_properties --pilot pilot
--output DIR`` fits the calibration and joint rows of the calibration cells on the ``pilot``
stream (400 draws each), ``--pilot extpilot`` on the ``extpilot`` stream (2,000);
``--scenes`` picks cells.  The run checkpoints every key under ``DIR/checkpoints`` and resumes
when rerun into the same ``DIR``; it writes ``<stage>-rows.csv.gz``, ``<stage>-failures.csv``,
``<stage>-rows-read.csv`` (:func:`pilot_readings`, one line per row) and ``<stage>-cells.csv``
(per cell, with the step-4 reading over the rows present).  ``--read DIR ...`` recomputes the
readings from written rows.  Every thread variable must be 1.  The plain pilot of the six
fixed-learner cells (at ``88ad9e50``) is committed in ``tests/studies/blip_projection_pilot/``;
N-sl's pilot and every extended pilot run on a cloud runner.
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
from tests.studies import blip_projection_sizing as sizing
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
#: bias controls and SNM-P0's paired positives).  Every cell of one kind reads one rule.
DIFFERENTIAL_SCENES = ("p_cf", "d_q", "c_later", "c_pre", "snm_p0")
#: The families a pilot fits: each calibration cell's coefficient rows and its joint row.
PILOT_FAMILIES = (study.CALIBRATION, study.JOINT)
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

    def readers_of(self, scene: str, stage: str) -> tuple[study.Reader, ...]:
        """The rows a key of ``scene`` writes: all of them, or a pilot's calibration rows."""
        mine = [reader for reader in self.readers if reader.scene == scene]
        if stage != "property":
            mine = [
                reader
                for reader in mine
                if reader.family in PILOT_FAMILIES
                and reader.role == "positive"
                and reader.fit == scene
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
        fits = scene.fits if stage == "property" else (name,)
        seed = study.fit_seed(name, replicate, stage, self.record)
        results = {fit: study.run_fit(study.FITS[fit], scene.law, frame, seed) for fit in fits}
        requested = self.count(name, stage, budget or None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return [
                _row(
                    reader,
                    results,
                    scene.fits[0],
                    replicate=replicate,
                    n=scene.n,
                    requested=requested,
                )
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
        return rows.reindex(columns=list(REPLICATE_COLUMNS)).sort_values(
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
        summary, rates = apply_shared_verdicts(rows, record, rate_labels=())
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


def pilot_readings(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Steps 1, 3 and 4 of plan 5.4 on pilot rows: per row, per cell, and the stops.

    Per coefficient row: the SE ratio :math:`\\hat r` (mean SE over the empirical SD), the
    standardized bias, the coverage with its exact 99% interval, :math:`\\hat c_j` (the mean
    squared delta-method influence of :math:`\\hat r`), and step 3's legs at
    :data:`~tests.studies.blip_projection_sizing.CONFIRMATION_LEVEL`.  Per joint row: the
    coverage and its legs.  Per cell: step 1's plug-in pass probability at R = 4,400 and
    whether it is below 0.90 (an extension; every cell is extended in any case).  The stops of
    step 4 read the rows of every cell present, paired by replicate index; with fewer than the
    42 rows they are a partial reading and say so.
    """
    level = sizing.CONFIRMATION_LEVEL
    z = float(norm.ppf(0.5 + level / 2.0))
    margins = STUDY.margins
    out = []
    pivots: dict[str, pd.DataFrame] = {}
    for (family, cell), group in rows.groupby(["property", "cell"], sort=False):
        group = group.sort_values("replicate")
        count = len(group)
        covered = int(group["covered"].sum())
        coverage99 = clopper_pearson(covered, count, confidence_level=margins.confidence_level)
        coverage_leg = clopper_pearson(covered, count, confidence_level=level)
        line: dict[str, Any] = {
            "property": family,
            "cell": cell,
            "scene": str(cell).rsplit("__", 1)[-1]
            if family == study.CALIBRATION
            else str(cell).split("__", 1)[0],
            "replicates": count,
            "coverage": covered / count,
            "coverage_ci_lower": coverage99.low,
            "coverage_ci_upper": coverage99.high,
            "coverage_confirmed": not coverage_leg.low <= 1.0 - margins.alpha <= coverage_leg.high,
        }
        if family == study.CALIBRATION:
            theta = group["estimate"].to_numpy(float)[:, None]
            se = group["std_error"].to_numpy(float)[:, None]
            sd = float(theta.std(ddof=1))
            ratio = float(se.mean()) / sd
            delta = float(_delta_se(theta, se)[0])
            line.update(
                se_ratio=ratio,
                standardized_bias=float((theta.mean() - group["truth"].iloc[0]) / sd),
                c_hat=float((sizing.ratio_influence(theta, se) ** 2).mean()),
                se_ratio_delta_se=delta,
                ratio_confirmed=not ratio - z * delta <= 1.0 <= ratio + z * delta,
            )
            pivots[str(cell)] = group.set_index("replicate")[["estimate", "std_error"]]
        out.append(line)
    readings = pd.DataFrame(out)
    cells = []
    for scene in dict.fromkeys(readings["scene"]):
        mine = readings.loc[readings["scene"] == scene]
        coefficient = mine.loc[mine["property"] == study.CALIBRATION]
        joint = mine.loc[mine["property"] == study.JOINT]
        plug_in = sizing.plug_in_cell_pass(sizing.R_CAL, coefficient["se_ratio"].to_numpy())
        joint_half = (
            sizing.joint_half(sizing.R_CAL, float(joint["coverage"].iloc[0]))
            if len(joint)
            else float("nan")
        )
        cells.append(
            {
                "scene": scene,
                "replicates": int(mine["replicates"].min()),
                "rows": len(coefficient),
                "min_se_ratio": float(coefficient["se_ratio"].min()),
                "max_se_ratio": float(coefficient["se_ratio"].max()),
                "max_abs_standardized_bias": float(coefficient["standardized_bias"].abs().max()),
                "min_coverage": float(coefficient["coverage"].min()),
                "joint_coverage": float(joint["coverage"].iloc[0]) if len(joint) else float("nan"),
                "plug_in": plug_in,
                "plug_in_with_joint": plug_in * joint_half,
                "below_extend": plug_in < sizing.PLUGIN_EXTEND,
                "confirmed_legs": int(
                    mine["coverage_confirmed"].sum() + coefficient["ratio_confirmed"].sum()
                ),
            }
        )
    stops: dict[str, Any] = {"rows": len(pivots), "of": sizing.SE_ROWS}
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
            partial=len(pivots) < sizing.SE_ROWS,
        )
    return readings, pd.DataFrame(cells), stops


def _head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - outside a checkout
        return "unknown"


def run_pilot(
    stage: str, output: Path, *, scenes: Sequence[str] | None = None, n_jobs: int = STUDY_JOBS
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit a pilot stage into ``output``, resuming from its checkpoints, and read it."""
    if stage not in STAGE_REPLICATES:
        raise ValueError(f"no pilot stage {stage!r}; expected one of {sorted(STAGE_REPLICATES)}")
    chosen = study.CALIBRATION_SCENES if scenes is None else tuple(scenes)
    unknown = sorted(set(chosen) - set(study.CALIBRATION_SCENES))
    if unknown:
        raise ValueError(f"the pilots read the calibration cells only, not {unknown}")
    output.mkdir(parents=True, exist_ok=True)
    keys = PLAN.payloads(stage=stage, scenes=chosen)
    started = time.perf_counter()
    with recording(STUDY.implementation, witness=PROPERTY_WITNESS) as recorded:
        rows = PLAN.fit(
            keys, n_jobs, label=f"properties/{stage}", checkpoint=output / "checkpoints"
        )
    seconds = time.perf_counter() - started
    rows.to_csv(
        output / f"{stage}-rows.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    failures = recorded.failures
    if failures is not None and len(failures):
        failures.to_csv(output / f"{stage}-failures.csv", index=False)
    readings, cells, stops = pilot_readings(rows)
    readings.to_csv(output / f"{stage}-rows-read.csv", index=False)
    cells.to_csv(output / f"{stage}-cells.csv", index=False)
    (output / f"{stage}-run.json").write_text(
        json.dumps(
            {
                "stage": stage,
                "scenes": list(chosen),
                "keys": len(keys),
                "failed_keys": 0 if failures is None else len(failures),
                "head": _head(),
                "jobs": n_jobs,
                "seconds": round(seconds, 1),
                "python": platform.python_version(),
                "n_learners": study.N_LEARNERS,
                "learned_folds": study.LEARNED_FOLDS,
                "stops": stops,
            },
            indent=1,
            default=float,
        )
        + "\n",
        encoding="utf-8",
    )
    return readings, cells, stops


def _main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pilots of study blip-projection (plan 5.4).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", choices=sorted(STAGE_REPLICATES))
    group.add_argument("--read", nargs="+", type=Path, help="rows files to read")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--jobs", type=int, default=STUDY_JOBS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.read:
        rows = pd.concat([pd.read_csv(path) for path in args.read], ignore_index=True)
        readings, cells, stops = pilot_readings(rows)
    else:
        if args.output is None:
            raise SystemExit("a pilot needs --output, the directory it checkpoints and writes into")
        unset = [
            name
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
            if os.environ.get(name) != "1"
        ]
        if unset:
            raise SystemExit(f"set {', '.join(unset)} to 1 before a pilot")
        readings, cells, stops = run_pilot(
            args.pilot, args.output, scenes=args.scenes, n_jobs=args.jobs
        )
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(readings.to_string())
        print(cells.to_string())
    print(json.dumps(stops, indent=1, default=float))
    sys.stdout.flush()


__all__ = [
    "DIFFERENTIAL_BUDGET",
    "FAILURE_BOUND",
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
    "pilot_readings",
    "run_pilot",
    "shard_checkpoints",
    "shard_payloads",
    "smoke_keys",
    "summarize_properties",
]

if __name__ == "__main__":
    _main()
