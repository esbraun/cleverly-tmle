"""Repeated-sampling properties of the ``riesz-point`` draft (R1 plan 5.2).

Three draw groups, each on its own named stream (``stream_seed(record, "property_sample",
group, n, replicate)``, fit seed under ``"fit_seed"``):

``ladder`` (n = 500, 1,000, 2,000, 4,000)
    One NA draw fits every arm of :func:`~tests.studies.riesz_point.ladder_arms`. It writes the
    ``union_bias`` positives, A-Qwrong's ``coverage_floor`` cells, the ``paired_separation``
    pair (D-Qwrong and C-additive on the same draw), the calibration positives at n = 2,000 and
    the ``reported`` rows of the smallest rung.
``bothwrong`` (n = 4,000)
    C-bothwrong-A and C-bothwrong-D: the ``union_bias`` controls, which must fail.
``invalid`` (n = 2,000)
    A-both read with the plug-in-only SE (C-invalid), which must fail calibration.

Ratios are read on the log scale. A fixed-dictionary arm's rows read the would-be interval.

Verdicts (:func:`summarize_properties`): calibration on the control-variate leg (plan rev 8,
5.1; :func:`~tests.studies.riesz_sizing.cv_verdicts`, the empirical verdict kept beside it) on
the positives, and its interval wholly below the band for C-invalid, with the leg's condition
re-run on the run's rows (``oracle_condition``); the shared bias-row rule on
``union_bias`` (a positive's standardized-bias interval inside 0.25, a control's wholly
outside); the coverage floor (exact 99% lower bound at least 0.90); the paired separation and
detection check of :mod:`tests.studies.riesz_point`. The ``reported`` rows state no verdict;
nor do the reported readings: D-both's mean SE over A-both's per rung
(``direct_analytic_se``) and the ``c1`` edge shares (``c1_edges``).

The failure accounting's rules for ``coverage_floor`` and ``paired_separation`` are declared at
the declaration commit, with the counts the pilots fix (:data:`PROPERTY_RULES` holds the shared
ones).
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _riesz_laws as laws
from tests.studies import riesz_point as study
from tests.studies import riesz_sizing as sizing
from tests.studies import riesz_study_tools as tools
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, payload_cell, payload_replicate
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    bias_role_rule,
    bias_role_verdicts,
    finish,
)
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY: Final = study.STUDY
PROPERTY_CELLS: Final = study.PROPERTY_CELLS
REPLICATES: Final = study.PROPERTY_REPLICATES
FAILURE_BOUND: Final = study.FAILURE_BOUND
PROPERTY_WITNESS: Final = property_verdicts.SAMPLE_WITNESS
TRUTHS: Final = study.TRUTHS
ROW_COLUMNS: Final[tuple[str, ...]] = (*tools.ORACLE_COLUMNS, *tools.EDGE_COLUMNS)

#: The draw groups and their sizes.
GROUPS: Final[tuple[tuple[str, int], ...]] = (
    *(("ladder", n) for n in study.LADDER),
    ("bothwrong", study.CONTROL_N),
    ("invalid", study.CALIBRATION_N),
)

_Key = tuple[tuple[str, str, int, int, int, int, int]]


def _cells(group: str, n: int) -> list[tuple[str, str, str, str, str]]:
    """``(family, cell, role, arm, estimand)`` of every row a draw of ``group`` at ``n`` writes."""
    out: list[tuple[str, str, str, str, str]] = []
    if group == "bothwrong":
        for arm in study.CONTROL_ARMS:
            for e in study.SEPARATION_ESTIMANDS:
                out.append(("union_bias", study.cell(arm, e, n), "control", arm, e))
        return out
    if group == "invalid":
        name = study.cell("C-invalid", "ate", n, "plugin_only_control")
        return [("interval_calibration", name, "control", "A-both", "ate")]
    if n not in study.GATED_RUNGS:
        for arm in study.LADDER_ARMS:
            for e in study.ESTIMANDS:
                out.append(("reported", study.cell(arm, e, n), "diagnostic", arm, e))
        return out
    for arm in ("A-both", "A-Qwrong", "A-gwrong", "D-both", "D-alphawrong"):
        for e in study.ESTIMANDS:
            out.append(("union_bias", study.cell(arm, e, n), "positive", arm, e))
    for e in study.ESTIMANDS:
        out.append(("coverage_floor", study.cell("A-Qwrong", e, n), "positive", "A-Qwrong", e))
    for arm, role in (("D-Qwrong", "positive"), ("C-additive", "control")):
        for e in study.SEPARATION_ESTIMANDS:
            out.append(("paired_separation", study.cell(arm, e, n), role, arm, e))
    if n == study.CALIBRATION_N:
        for arm in ("A-both", "D-both"):
            for e in study.CALIBRATION_ESTIMANDS:
                name = study.cell(arm, e, n, "declared")
                out.append(("interval_calibration", name, "positive", arm, e))
    return out


def _arms(group: str, n: int) -> tuple[str, ...]:
    if group == "bothwrong":
        return study.CONTROL_ARMS
    if group == "invalid":
        return ("A-both",)
    return study.ladder_arms(n)


def _draw(key: _Key) -> pd.DataFrame:
    _, _, _, n, _, sample_seed, _ = key[0]
    return study.LAW.draw(n, sample_seed)


def _group(label: str) -> str:
    """The draw group of a key's label ``<group>_n<n>``."""
    return label.rsplit("_n", 1)[0]


def _cells_of(key: _Key) -> list[str]:
    _, label, _, n, _, _, _ = key[0]
    return [f"{family}/{name}" for family, name, *_ in _cells(_group(label), n)]


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    _, label, replicate, n, requested, _, fit_seed = key[0]
    group = _group(label)
    fits = {arm: tools.fit_arm(study.ARMS[arm], frame, fit_seed) for arm in _arms(group, n)}
    phi = tools.arm_phi(study.LAW, frame, TRUTHS)
    edges = {arm: tools.c1_edges(result) for arm, result in fits.items()}
    rows = []
    for family, name, role, arm, estimand in _cells(group, n):
        result = fits[arm]
        if group == "invalid":
            reading = tools.plugin_only_row(result, estimand, TRUTHS[estimand])
        else:
            reading = tools.inference_row(
                result.estimates[estimand],
                TRUTHS[estimand],
                laws.ARM_ESTIMANDS[estimand] == "log",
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
                **tools.oracle_columns(phi[estimand], laws.inference_truth(TRUTHS, estimand)),
                **edges[arm],
            }
        )
    return rows


def _payloads(record: StudyRecord, replicates: int) -> list[_Key]:
    out = []
    for group, n in GROUPS:
        family = _cells(group, n)[0][0]
        for replicate in range(replicates):
            sample_seed, fit_seed = (
                stream_seed(record, stream, group, n, replicate)
                for stream in ("property_sample", "fit_seed")
            )
            out.append(
                ((family, f"{group}_n{n}", replicate, n, replicates, sample_seed, fit_seed),)
            )
    return out


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, cap: int | None = None
) -> pd.DataFrame:
    """Fit every property draw and return one row per cell and draw.

    ``record`` and ``cap`` exist for a smoke on a throwaway record; the declared run passes
    neither.
    """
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


def separation_verdicts(summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    """The paired gate and the detection check, written into ``summary`` in place."""
    family = rows["property"] == "paired_separation"
    for column in ("raw_bias_lower", "raw_bias_upper", "tau", "limit"):
        summary[column] = np.nan
    for n in study.GATED_RUNGS:
        for e in study.SEPARATION_ESTIMANDS:
            bounds = {}
            for arm in ("D-Qwrong", "C-additive"):
                name = study.cell(arm, e, n)
                group = rows.loc[family & (rows["cell"] == name)]
                errors = group["estimate"].to_numpy(float) - group["truth"].to_numpy(float)
                lower, upper = sizing.raw_bias_bounds(
                    np.array([errors.mean()]), np.array([errors.std(ddof=1)]), len(errors)
                )
                bounds[arm] = (float(lower[0]), float(upper[0]))
            limit = study.ADDITIVE_LIMITS[e]
            tau = 0.5 * min(bounds["C-additive"][0], limit)
            for arm, passed in (
                ("D-Qwrong", bounds["D-Qwrong"][1] < tau),
                ("C-additive", bounds["C-additive"][0] > 0.5 * limit),
            ):
                mask = (summary["property"] == "paired_separation") & (
                    summary["cell"] == study.cell(arm, e, n)
                )
                summary.loc[mask, "raw_bias_lower"] = bounds[arm][0]
                summary.loc[mask, "raw_bias_upper"] = bounds[arm][1]
                summary.loc[mask, "tau"] = tau
                summary.loc[mask, "limit"] = limit
                summary.loc[mask, "passed"] = bool(passed)


def var_eff_of_cells() -> dict[str, float]:
    """Each declared cell's efficient variance on its inference scale."""
    return {
        name: TRUTHS[f"var_{estimand}"]
        for group, n in GROUPS
        for _, name, _, _, estimand in _cells(group, n)
    }


def reported_rows(rows: pd.DataFrame) -> list[dict[str, Any]]:
    """The reported readings: D-both's mean SE over A-both's per rung, and the ``c1`` edge shares."""
    out: list[dict[str, Any]] = []
    for n in study.LADDER:
        for e in study.ESTIMANDS:
            means = {
                arm: float(rows.loc[rows["cell"] == study.cell(arm, e, n), "std_error"].mean())
                for arm in ("A-both", "D-both")
            }
            out.append(
                {
                    "property": "direct_analytic_se",
                    "cell": f"na__D-both_over_A-both_{e}_n{n}",
                    "role": "diagnostic",
                    "mean": means["D-both"] / means["A-both"],
                    "passed": True,
                }
            )
    for cell, group in rows.groupby("cell"):
        if group["c1_low_edge"].isna().all():
            continue
        out.append(
            {
                "property": "c1_edges",
                "cell": cell,
                "role": "diagnostic",
                "mean": float(group["c1_low_edge"].mean()),
                "upper": float(group["c1_high_edge"].mean()),
                "passed": True,
            }
        )
    return out


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Every cell's verdict: calibration (the control-variate leg, C-invalid included), union
    bias, coverage floor, separation, the oracle condition and the reported readings."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    margins = STUDY.margins
    conditions = sizing.cv_verdicts(
        summary,
        rows,
        var_eff=var_eff_of_cells(),
        seed_of=lambda cell: stream_seed(STUDY, "cv_calibration", cell),
        coverage_band=margins.calibration_coverage,
        se_band=margins.calibration_se_ratio,
    )
    bias_role_verdicts(summary, families=["union_bias"])
    floor = summary["property"] == "coverage_floor"
    summary.loc[floor, "passed"] = summary.loc[floor, "coverage_ci_lower"] >= margins.coverage_floor
    separation_verdicts(summary, rows)
    summary.loc[summary["property"] == "reported", "passed"] = True
    return finish(
        sizing.with_extra_rows(summary, [conditions, pd.DataFrame(reported_rows(rows))]), rates
    )


#: The shared rules of the failure accounting; the custom families' rules are declared with
#: the declaration commit.
PROPERTY_RULES: Final = (bias_role_rule(["union_bias"]),)

__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "REPLICATES",
    "generate_property_rows",
    "summarize_properties",
]
