"""Repeated-sampling properties of the ``riesz-regimen`` study (R1 plan 5.4).

Three draw groups, each on its own named stream (``stream_seed(record, "property_sample",
group, n, replicate)``, fit seed under ``"fit_seed"``):

``ladder`` (n = 1,000, 2,000, 4,000)
    One law-RL draw fits A-both, D-both, A-Qwrong and D-Qwrong with one fit seed. It writes
    the ``regimen_bias`` positives of the first three at every estimand and rung, D-Qwrong's
    ``reported`` rows (bias, coverage and SE ratio, no verdict), and the calibration positives
    of A-both and D-both at n = 2,000.
``bothwrong`` (n = 4,000)
    C-bothwrong (intercept-only mechanisms, node-2 outcome without ``L1``) on ``s00``, ``d``
    and the contrast: ``regimen_bias`` controls, whose bias interval must lie wholly outside
    0.25.
``invalid`` (n = 2,000)
    A-both read with the plug-in-only SE on the contrast (C-invalid), which must fail
    calibration.

Verdicts (:func:`summarize_properties`): calibration on the control-variate leg (plan 5.1;
:func:`~tests.studies.riesz_sizing.cv_verdicts`, the empirical verdict kept beside it) on the
positives, and its interval wholly below the band for C-invalid, with the leg's condition
re-run on the run's rows (``oracle_condition``); the shared bias-role rule on
``regimen_bias`` (a positive's standardized-bias interval inside 0.25, a control's wholly
outside it). Reported, with no verdict: D-both's mean SE over
A-both's per rung and estimand (``direct_analytic_se``), the ``c1`` edge shares
(``c1_edges``) and each cell's share of unsolved fits (``unsolved_fits``).

Failure accounting (:data:`PROPERTY_RULES`): ``regimen_bias`` reads the shared bias-role rule;
``interval_calibration`` the control-variate rule, whose lost draws' ``L`` is regenerated from
their seeds (:func:`oracle_of`); ``oracle_condition`` its own rule, which pools the lost draws'
moments regenerated the same way.
"""

from __future__ import annotations

from typing import Any, Final

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _riesz_regimen_law as law
from tests.studies import riesz_regimen as study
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
#: The row columns beyond the shared schema: the oracle term, the ``c1`` edges, and whether
#: every node score equation and direct solve met its tolerance (an unsolved direct fit is kept,
#: with its estimate and SE as reported, and counted in ``unsolved_fits``).
ROW_COLUMNS: Final[tuple[str, ...]] = (*tools.ORACLE_COLUMNS, *tools.EDGE_COLUMNS, "solved")

#: The draw groups and their sizes.
GROUPS: Final[tuple[tuple[str, int], ...]] = (
    *(("ladder", n) for n in study.LADDER),
    ("bothwrong", study.CONTROL_N),
    ("invalid", study.CALIBRATION_N),
)

_Key = tuple[tuple[str, str, int, int, int, int, int]]


def _cells(group: str, n: int) -> list[tuple[str, str, str, str, str]]:
    """``(family, cell, role, arm, estimand)`` of every row a draw of ``group`` at ``n`` writes."""
    if group == "invalid":
        name = study.cell("C-invalid", study.CONTROL_ESTIMAND, n, "plugin_only_control")
        return [("interval_calibration", name, "control", "A-both", study.CONTROL_ESTIMAND)]
    if group == "bothwrong":
        return [
            ("regimen_bias", study.cell(study.CONTROL_ARM, e, n), "control", study.CONTROL_ARM, e)
            for e in study.CONTROL_ESTIMANDS
        ]
    out = [
        ("regimen_bias", study.cell(arm, e, n), "positive", arm, e)
        for arm in study.BIAS_ARMS
        for e in study.ESTIMANDS
    ]
    out += [
        ("reported", study.cell(arm, e, n), "diagnostic", arm, e)
        for arm in study.REPORTED_ARMS
        for e in study.ESTIMANDS
    ]
    if n == study.CALIBRATION_N:
        for arm in study.CORRECT_ARMS:
            for e in study.CALIBRATION_ESTIMANDS:
                name = study.cell(arm, e, n, "declared")
                out.append(("interval_calibration", name, "positive", arm, e))
    return out


def _arms(group: str) -> tuple[str, ...]:
    if group == "invalid":
        return ("A-both",)
    if group == "bothwrong":
        return (study.CONTROL_ARM,)
    return study.LADDER_ARMS


def _draw(key: _Key) -> pd.DataFrame:
    _, _, _, n, _, sample_seed, _ = key[0]
    return law.draw(n, sample_seed)


def _group(label: str) -> str:
    """The draw group of a key's label ``<group>_n<n>``."""
    return label.rsplit("_n", 1)[0]


def _cells_of(key: _Key) -> list[str]:
    _, label, _, n, _, _, _ = key[0]
    return [f"{family}/{name}" for family, name, *_ in _cells(_group(label), n)]


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    _, label, replicate, n, requested, _, fit_seed = key[0]
    group = _group(label)
    fits = {arm: study.fit_arm(study.ARMS[arm], frame, fit_seed) for arm in _arms(group)}
    oracle = study.oracle(frame)
    edges = {arm: study.c1_edges(result) for arm, result in fits.items()}
    rows = []
    for family, name, role, arm, estimand in _cells(group, n):
        result = fits[arm]
        if group == "invalid":
            reading = study.plugin_only_row(result, estimand)
        else:
            reading = study.reading(result, estimand)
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
                **oracle[estimand],
                **edges[arm],
                "solved": int(study.solved(result)),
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


def var_eff_of_cells() -> dict[str, float]:
    """Each declared cell's efficient variance."""
    return {
        name: study.VAR_EFF[estimand]
        for group, n in GROUPS
        for _, name, _, _, estimand in _cells(group, n)
    }


def reported_rows(rows: pd.DataFrame) -> list[dict[str, Any]]:
    """The reported readings: D-both's mean SE over A-both's, the ``c1`` edge shares, and each
    cell's share of unsolved fits."""
    out: list[dict[str, Any]] = []
    for n in study.LADDER:
        for e in study.ESTIMANDS:
            means = {
                arm: float(rows.loc[rows["cell"] == study.cell(arm, e, n), "std_error"].mean())
                for arm in study.CORRECT_ARMS
            }
            out.append(
                {
                    "property": "direct_analytic_se",
                    "cell": f"rl__D-both_over_A-both_{e}_n{n}",
                    "role": "diagnostic",
                    "mean": means["D-both"] / means["A-both"],
                    "passed": True,
                }
            )
    for cell, group in rows.groupby("cell"):
        out.append(
            {
                "property": "unsolved_fits",
                "cell": cell,
                "role": "diagnostic",
                "mean": float(1.0 - group["solved"].mean()),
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
    """Every cell's verdict: calibration (the control-variate leg, C-invalid included), bias,
    the oracle condition and the reported readings."""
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
    bias_role_verdicts(summary, families=["regimen_bias"])
    summary.loc[summary["property"] == "reported", "passed"] = True
    return finish(
        sizing.with_extra_rows(summary, [conditions, pd.DataFrame(reported_rows(rows))]), rates
    )


#: Each declared cell's draw group, rung and estimand, for regenerating a lost draw's ``L``.
_CELL_DRAWS: Final[dict[str, tuple[str, int, str]]] = {
    name: (group, n, estimand)
    for group, n in GROUPS
    for _, name, _, _, estimand in _cells(group, n)
}


def oracle_of(record: StudyRecord, cell: str, replicate: int) -> dict[str, float]:
    """A property draw's oracle columns for ``cell`` (``L`` and the moments of ``phi``),
    regenerated from its sample seed (no fit)."""
    group, n, estimand = _CELL_DRAWS[cell]
    frame = law.draw(n, stream_seed(record, "property_sample", group, n, replicate))
    return tools.oracle_columns(law.phi(frame, estimand), TRUTHS[estimand])


#: The failure accounting: every family this module computes declares its rule, so a lost
#: draw is accounted on the statistic its verdict reads.
PROPERTY_RULES: Final = (
    bias_role_rule(["regimen_bias"]),
    sizing.cv_calibration_rule(var_eff=var_eff_of_cells(), oracle_of=oracle_of),
    sizing.oracle_condition_rule(
        var_eff=var_eff_of_cells(), oracle_of=oracle_of, families=("interval_calibration",)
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
