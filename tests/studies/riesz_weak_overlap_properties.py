"""Repeated-sampling properties of the ``riesz-weak-overlap`` study (R1 plan 5.5).

One draw group per rung (moderate, weak, severe; n = 2,000), each on its own named stream
(``stream_seed(record, "property_sample", rung, n, replicate)``, fit seed under
``"fit_seed"``). Each draw fits both arms; each row carries the library's shipped tail flag
(:data:`~tests.studies.riesz_study_tools.TAILS_COLUMNS`) and the arm's three study statistics
(:data:`~tests.studies.riesz_study_tools.OVERLAP_STATISTICS`) beside the shared schema.

Each row also carries the oracle term ``L`` of the control-variate reading (plan rev 8, 5.1):
every cell reports its control-variate ratio, and ``oracle_condition`` rows re-run the leg's
condition on the moderate rung's rows.

Verdicts (:func:`summarize_properties`):

- ``coverage_floor`` (moderate, both arms): the exact 99% lower bound of coverage at least 0.90;
- ``reported`` (weak and severe, both arms): bias, coverage and SE ratio, no verdict;
- ``diagnostic_response`` (summary rows, :data:`~tests.studies.riesz_weak_overlap.RESPONSE_CELLS`):
  the firing rate of the shipped flag (``Tails.extreme`` on any stage), its exact 99% lower
  bound at least 0.80 at severe and its upper bound at most 0.10 at moderate. The study
  statistics' firing rate under :data:`~tests.studies.riesz_weak_overlap.THRESHOLDS` is
  reported beside it (``study_firing_rate``), with no verdict.

Failure accounting (:data:`PROPERTY_RULES`, design review B1): ``coverage_floor`` reads the
exact floor and ``diagnostic_response`` :func:`response_rule`.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _riesz_laws as laws
from tests.studies import riesz_sizing as sizing
from tests.studies import riesz_study_tools as tools
from tests.studies import riesz_weak_overlap as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, payload_cell, payload_replicate
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY: Final = study.STUDY
PROPERTY_CELLS: Final = study.PROPERTY_CELLS
REPLICATES: Final = study.PROPERTY_REPLICATES
FAILURE_BOUND: Final = study.FAILURE_BOUND
PROPERTY_WITNESS: Final = property_verdicts.SAMPLE_WITNESS
ROW_COLUMNS: Final[tuple[str, ...]] = (
    *tools.TAILS_COLUMNS,
    *tools.OVERLAP_STATISTICS,
    *tools.ORACLE_COLUMNS,
    *tools.EDGE_COLUMNS,
)

_Key = tuple[tuple[str, str, int, int, int, int, int]]


def _family(rung: str) -> str:
    return "coverage_floor" if rung == "moderate" else "reported"


def _cells(rung: str) -> list[tuple[str, str, str, str]]:
    """``(family, cell, role, arm)`` of every row a draw at ``rung`` writes."""
    role = "positive" if rung == "moderate" else "diagnostic"
    return [(_family(rung), study.cell(arm, rung), role, arm) for arm in study.ARMS]


def _rung(label: str) -> str:
    return label.rsplit("_n", 1)[0]


def _draw(key: _Key) -> pd.DataFrame:
    _, label, _, n, _, sample_seed, _ = key[0]
    return laws.overlap_law(_rung(label)).draw(n, sample_seed)


def _cells_of(key: _Key) -> list[str]:
    _, label, _, _, _, _, _ = key[0]
    return [f"{family}/{name}" for family, name, *_ in _cells(_rung(label))]


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    _, label, replicate, n, requested, _, fit_seed = key[0]
    rung = _rung(label)
    truths = study.TRUTHS[rung]
    phi = tools.arm_phi(laws.overlap_law(rung), frame, truths)[study.ESTIMAND]
    rows = []
    for family, name, role, arm in _cells(rung):
        result = study.fit(arm, frame, fit_seed)
        reading = tools.inference_row(
            result.estimates[study.ESTIMAND], study.TRUTHS[rung][study.ESTIMAND], False
        )
        rows.append(
            {
                "property": family,
                "cell": name,
                "role": role,
                "replicate": replicate,
                "n": n,
                "requested_replicates": requested,
                "failed_replicates": 0,
                **reading,
                **tools.library_tails(result),
                **tools.overlap_statistics(result),
                **tools.oracle_columns(phi, truths[study.ESTIMAND]),
                **tools.c1_edges(result),
            }
        )
    return rows


def _payloads(record: StudyRecord, replicates: int) -> list[_Key]:
    out = []
    for rung in study.RUNGS:
        for replicate in range(replicates):
            sample_seed, fit_seed = (
                stream_seed(record, stream, rung, study.N, replicate)
                for stream in ("property_sample", "fit_seed")
            )
            label = f"{rung}_n{study.N}"
            out.append(
                ((_family(rung), label, replicate, study.N, replicates, sample_seed, fit_seed),)
            )
    return out


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, cap: int | None = None
) -> pd.DataFrame:
    """Fit every property draw and return one row per cell and draw, with its statistics."""
    replicates = REPLICATES if cap is None else min(cap, REPLICATES)
    outcomes = fit_properties(
        _payloads(record, replicates),
        _replication,
        cells_of=_cells_of,
        cell_of=payload_cell,
        replicate_of=payload_replicate,
        n_jobs=n_jobs,
        draw=_draw,
    )
    rows = pd.DataFrame([row for records in outcomes for row in records])
    declared = {(f, c) for f, cells in PROPERTY_CELLS.items() for c in cells}
    written = set(zip(rows["property"], rows["cell"], strict=True))
    if written != declared:
        raise RuntimeError(f"cells {sorted(written ^ declared)} differ from the declaration")
    return rows.loc[:, [*REPLICATE_COLUMNS, *ROW_COLUMNS]]


def response_passes(rung: str, low: float, high: float) -> bool:
    """The response gate on the firing rate's exact interval: the floor at severe, the ceiling
    at moderate."""
    if rung == "severe":
        return bool(low >= study.SEVERE_FIRING_FLOOR)
    return bool(high <= study.MODERATE_FIRING_CEILING)


def response_rows(
    rows: pd.DataFrame, columns: Any, thresholds: Any = study.THRESHOLDS
) -> pd.DataFrame:
    """The diagnostic-response rows: the shipped flag's firing rate and its gate per arm at both
    ends, with the study statistics' firing rate under ``thresholds`` reported beside it."""
    out = []
    for name in study.RESPONSE_CELLS:
        rung = name.split("_", 1)[1]
        group = rows.loc[rows["cell"] == name]
        entry: dict[str, Any] = {
            "property": "diagnostic_response",
            "cell": name,
            "role": "positive",
            "replicates": len(group),
            "failed_replicates": int(group["failed_replicates"].max()) if len(group) else 0,
            "firing_rate": np.nan,
            "firing_ci_lower": np.nan,
            "firing_ci_upper": np.nan,
            "study_firing_rate": np.nan,
            "passed": False,
        }
        if len(group):
            fired = int(group["tails_extreme"].to_numpy(float).sum())
            low, high = sizing.clopper_pearson(fired, len(group))
            entry |= {
                "firing_rate": fired / len(group),
                "firing_ci_lower": low,
                "firing_ci_upper": high,
            }
            entry["passed"] = response_passes(rung, low, high)
        if thresholds is not None and len(group):
            entry["study_firing_rate"] = float(
                np.mean(
                    [
                        tools.fires(
                            dict(zip(tools.OVERLAP_STATISTICS, values, strict=True)), thresholds
                        )
                        for values in group.loc[:, list(tools.OVERLAP_STATISTICS)].to_numpy(float)
                    ]
                )
            )
        out.append(entry)
    frame = pd.DataFrame(out)
    extended = [*columns, *(c for c in frame.columns if c not in columns)]
    for column in extended:
        if column not in frame:
            frame[column] = np.nan
    return frame.loc[:, extended]


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Every cell's verdict, and the diagnostic-response rows."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    floor = summary["property"] == "coverage_floor"
    summary.loc[floor, "passed"] = (
        summary.loc[floor, "coverage_ci_lower"] >= STUDY.margins.coverage_floor
    )
    summary.loc[summary["property"] == "reported", "passed"] = True
    conditions = sizing.cv_verdicts(
        summary,
        rows,
        var_eff=var_eff_of_cells(),
        seed_of=lambda cell: stream_seed(STUDY, "cv_calibration", cell),
        coverage_band=STUDY.margins.calibration_coverage,
        se_band=STUDY.margins.calibration_se_ratio,
        condition_families=("coverage_floor",),
    )
    summary = sizing.with_extra_rows(summary, [conditions])
    extra = response_rows(rows, summary.columns)
    extra["property_passed"] = None
    return finish(pd.concat([summary, extra], ignore_index=True), rates)


def response_rule() -> pf.FamilyRule:
    """The ``diagnostic_response`` rule of :func:`response_rows` (design review B1): the exact
    interval of the firing rate at every split of the lost draws into fired and quiet."""

    def sources(row: pd.Series, rows: pd.DataFrame) -> list[tuple[str, str]]:
        cell = str(row["cell"])
        return [(_family(cell.split("_", 1)[1]), cell)]

    def judge(row: pd.Series, low: float, high: float) -> pf.Judged:
        rung = str(row["cell"]).split("_", 1)[1]
        if rung == "severe":
            slack = low - study.SEVERE_FIRING_FLOOR
        else:
            slack = study.MODERATE_FIRING_CEILING - high
        return pf.Judged(slack, response_passes(rung, low, high))

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return judge(row, float(row["firing_ci_lower"]), float(row["firing_ci_upper"]))

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        survivors = int(row["replicates"])
        fired = round(float(row["firing_rate"]) * survivors)
        k = ctx.k(row)
        return [
            (f"j={j} fired", judge(row, *sizing.clopper_pearson(fired + j, survivors + k)))
            for j in range(k + 1)
        ]

    return pf.FamilyRule(
        families=frozenset({"diagnostic_response"}),
        shared="response_rows",
        clauses=(
            pf.Clause("firing rate", "S3", pf.every, read, candidates, imputation=pf.SUPPORT),
        ),
        sources=sources,
    )


def var_eff_of_cells() -> dict[str, float]:
    """Each cell's efficient variance of the ATE at its rung."""
    return {
        study.cell(arm, rung): study.TRUTHS[rung][f"var_{study.ESTIMAND}"]
        for arm in study.ARMS
        for rung in study.RUNGS
    }


def oracle_of(record: StudyRecord, cell: str, replicate: int) -> dict[str, float]:
    """A property draw's oracle columns for ``cell``, regenerated from its sample seed."""
    rung = cell.split("_", 1)[1]
    frame = laws.overlap_law(rung).draw(
        study.N, stream_seed(record, "property_sample", rung, study.N, replicate)
    )
    truths = study.TRUTHS[rung]
    phi = tools.arm_phi(laws.overlap_law(rung), frame, truths)[study.ESTIMAND]
    return tools.oracle_columns(phi, truths[study.ESTIMAND])


#: The failure accounting (design review B1, repeat review N-b): the exact coverage floor,
#: the response gate's exact interval with the lost draws split between fired and quiet, and
#: the oracle condition with the lost draws' moments regenerated from their seeds.
PROPERTY_RULES: Final = (
    sizing.coverage_floor_rule(),
    response_rule(),
    sizing.oracle_condition_rule(
        var_eff=var_eff_of_cells(), oracle_of=oracle_of, families=("coverage_floor",)
    ),
)

__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "REPLICATES",
    "generate_property_rows",
    "summarize_properties",
]
