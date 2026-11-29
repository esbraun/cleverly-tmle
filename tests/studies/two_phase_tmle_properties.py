"""Repeated-sampling properties of ``two-phase-tmle`` (X7 study S1).

Two families on the same draws. Each property draw of a family fits all seven arms
(:data:`~tests.studies._two_phase_tmle_law.ARMS`) on one cohort:

``interval_calibration``
    The eight gated cells (:data:`~tests.studies.two_phase_tmle.CALIBRATION_LABELS`), each read
    by the shared calibration rule with no efficiency band, beside its shrunken-SE control
    (factor :data:`SHRUNKEN_SE_FACTOR`) and its noise control (one efficient SD), both derived
    from its own rows; the reweighted arm under the parametric fit (a gated
    ``inflated_se_control`` on the shift family, a reported diagnostic on the case-cohort
    family); and the reweighted arm under the booster while it is a reported diagnostic.
``design_bias``
    The complete-case arm of each family, a bias control read against the full-data truth, and
    the reweighted booster arm of a family the pilot moved here
    (:data:`~tests.studies.two_phase_tmle.BOOSTER_BIAS_GATED`).

A property draw's sample seed is ``stream_seed(record, "property_sample",
"interval_calibration", family, replicate)`` and its fit seed the same tuple with
``"fit_seed"`` first. A replication that raises is not redrawn; the failure accounting applies at
:data:`FAILURE_BOUND`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS
from tests.studies import _two_phase_tmle_law as law
from tests.studies import mtp_study_tools as tools
from tests.studies import two_phase_tmle as study
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    payload_cell,
    payload_replicate,
    replicate_row,
)
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    bias_role_rule,
    bias_role_verdicts,
    calibration_controls,
    calibration_derived,
    calibration_verdicts,
    finish,
)
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
PROPERTY_CELLS = study.PROPERTY_CELLS
CALIBRATION_N = study.PRIMARY_N
FAMILY = study.CALIBRATION

#: The calibration draws per family. Declared at 3,600, the count at target of eight cells at
#: the shared spread constant (:func:`at_target`); set before the declared run to the
#: ``declared`` count of :func:`calibration_count` on the pilot
#: (``tests/studies/two_phase_tmle_pilot.csv``), which ``test_two_phase_tmle_design`` checks.
CALIBRATION_REPLICATES = 3_600
#: The absolute ceiling, fixed before the pilot. A heavier-tailed pilot can push the count at
#: target past it; the run then proceeds at the ceiling, may come back red on a finite-sample
#: basis, and such a red is routed as the study's reading routes a red with no defect.
CALIBRATION_REPLICATES_CEILING = 6_000
#: The booster's bias control: the smallest pilot ``|bias| / SD`` and the power it needs.
BOOSTER_BIAS_FLOOR = 0.5
BOOSTER_POWER_FLOOR = 0.90


def at_target(c: float, cells: int = len(study.CALIBRATION_LABELS)) -> int | None:
    """The smallest multiple of 400 at which ``cells`` calibrated cells pass as a family.

    A cell at SE ratio 1 passes with probability ``p = cell_pass(1, R, c)``; the count is the
    smallest ``R`` with ``p ** cells >= 0.95`` and ``p >= 0.90``, or ``None`` below
    :data:`~tests.studies.mtp_study_tools.R_MAX` (``guide/studies.md``, "Calibration budgets
    across arms": each arm sized at target when the pilot cannot size the family).
    """
    for replicates in range(tools.R_STEP, tools.R_MAX + 1, tools.R_STEP):
        p = float(tools.cell_pass(np.array([1.0]), replicates, c)[0])
        if p**cells >= tools.FAMILY_TARGET and p >= tools.CELL_TARGET:
            return replicates
    return None


def calibration_count(
    se_ratios: Mapping[str, float], implied_c: Mapping[str, float]
) -> dict[str, Any]:
    """The declared count from a pilot, and the cells whose pilot must be extended.

    The count is :func:`at_target` for the cells of ``se_ratios`` at ``max(C_FIT, pilot c)``,
    never above :data:`CALIBRATION_REPLICATES_CEILING`. A cell whose plug-in pass probability at its pilot
    ratio and that count is below 0.90 is listed under ``extend``: its family's pilot is
    extended on new pilot draws before the declaration, and a departure the extension confirms
    is diagnosed.
    """
    c = max(tools.C_FIT, *implied_c.values())
    target = at_target(c, len(se_ratios))
    ceiling = CALIBRATION_REPLICATES_CEILING
    declared = ceiling if target is None else min(target, ceiling)
    plug_in = {
        cell: float(tools.cell_pass(np.array([ratio]), declared, c)[0])
        for cell, ratio in se_ratios.items()
    }
    extend = sorted(cell for cell, p in plug_in.items() if p < tools.CELL_TARGET)
    return {"c": c, "target": target, "declared": declared, "plug_in": plug_in, "extend": extend}


def booster_bias_gated(standardized_bias: float, replicates: int) -> bool:
    """Whether a pilot's booster bias makes the booster's reweighted arm a gated control."""
    size = abs(float(standardized_bias))
    power = tools.necessity_power(size, replicates, margin=STUDY.margins.standardized_bias)
    return size >= BOOSTER_BIAS_FLOOR and power >= BOOSTER_POWER_FLOOR


#: The shrunken-SE control: the reported SE times 0.70, the shared factor.
SHRUNKEN_SE_FACTOR = 0.70
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))

FAILURE_BOUND = study.FAILURE_BOUND
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

#: The positive arm of each label to the controls derived from it.
DERIVED_CELLS = calibration_derived(study.CALIBRATION_LABELS, positive_suffix=study.POSITIVE)

ROW_COLUMNS = study.HARNESS_COLUMNS

_Key = tuple[tuple[str, str, int, int, int, int, int]]


def _draw(key: _Key) -> pd.DataFrame:
    _, family, _, n, _, sample_seed, _ = key[0]
    return law.draw(family, n, sample_seed)


def _family_cells(family: str) -> list[str]:
    marker = f"_{family}__"
    return [
        f"{name}/{cell}"
        for name, cells in PROPERTY_CELLS.items()
        for cell in cells
        if marker in cell
    ]


def _cells_of(key: _Key) -> list[str]:
    """Every ``property/cell`` one draw writes, derived controls included."""
    return _family_cells(key[0][1])


def _placement(arm: str, family: str) -> tuple[str, str, str]:
    """``(property, cell, role)`` of one arm's row on one family."""
    if arm in study.PRIMARY_ARMS:
        return FAMILY, f"{study.cell_label(arm, family)}__{study.POSITIVE}", "positive"
    if arm == "reweighted_parametric":
        gated = study.PARAMETRIC_GATED[family]
        role = "control" if gated else property_verdicts.DIAGNOSTIC_ROLE
        return FAMILY, study.parametric_cell(family), role
    if arm == "reweighted_booster":
        where, cell = study.booster_cell(family)
        role = "control" if where == study.BIAS else property_verdicts.DIAGNOSTIC_ROLE
        return where, cell, role
    if arm == "complete_case":
        return study.BIAS, study.complete_case_cell(family), "control"
    raise KeyError(f"two-phase-tmle has no arm {arm!r}")


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    _, family, replicate, n, requested, _, fit_seed = key[0]
    rows = []
    for arm in law.ARMS:
        result, pi_min = law.fit(arm, family, frame, fit_seed)
        prop, cell, role = _placement(arm, family)
        row = replicate_row(
            property_name=prop,
            cell=cell,
            role=role,
            replicate=replicate,
            n=n,
            requested=requested,
            truth=law.TRUTH[family],
            estimate=result.estimates[law.ESTIMAND[family]],
            alpha=STUDY.margins.alpha,
        )
        row["pi_min"] = pi_min
        rows.append(row)
    return rows


def _payloads(record: StudyRecord, replicates: int) -> list[_Key]:
    out = []
    for family in law.FAMILIES:
        for replicate in range(replicates):
            sample_seed, fit_seed = (
                stream_seed(record, stream, FAMILY, family, replicate)
                for stream in ("property_sample", "fit_seed")
            )
            out.append(
                ((FAMILY, family, replicate, CALIBRATION_N, replicates, sample_seed, fit_seed),)
            )
    return out


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, cap: int | None = None
) -> pd.DataFrame:
    """Fit every property replication and return one row per cell and replication.

    ``record`` and ``cap`` exist for a smoke on a throwaway record; the declared run passes
    neither.
    """
    replicates = CALIBRATION_REPLICATES if cap is None else min(cap, CALIBRATION_REPLICATES)
    outcomes = fit_properties(
        _payloads(record, replicates),
        _replication,
        cells_of=_cells_of,
        cell_of=payload_cell,
        replicate_of=payload_replicate,
        n_jobs=n_jobs,
        draw=_draw,
        derived=DERIVED_CELLS,
    )
    rows = pd.DataFrame([row for records in outcomes for row in records])
    controls = calibration_controls(
        rows,
        record,
        labels=study.CALIBRATION_LABELS,
        efficiency_bounds=study.EFFICIENCY_BOUNDS,
        calibration_n=CALIBRATION_N,
        shrunken_se_factor=SHRUNKEN_SE_FACTOR,
        critical=CRITICAL,
        positive_suffix=study.POSITIVE,
    )
    rows = pd.concat([rows, controls], ignore_index=True)
    declared = {(name, cell) for name, cells in PROPERTY_CELLS.items() for cell in cells}
    found = set(zip(rows["property"], rows["cell"], strict=True))
    if found != declared:
        raise RuntimeError(f"cells {sorted(found ^ declared)} differ from the declaration")
    return rows.loc[:, [*REPLICATE_COLUMNS, *ROW_COLUMNS]]


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The calibration verdict of each cell and the bias verdict of each control."""
    summary, rates = apply_shared_verdicts(rows, STUDY, extra_columns=(), rate_labels=())
    calibration_verdicts(
        summary, margins=STUDY.margins, efficiency_band=None, positive_suffix=study.POSITIVE
    )
    bias_role_verdicts(summary, families=(study.BIAS,))
    return finish(summary, rates)


#: The declared rules of the failure accounting.
PROPERTY_RULES = (
    property_verdicts.calibration_rule(efficiency_band=None),
    bias_role_rule((study.BIAS,)),
)


__all__ = [
    "CALIBRATION_REPLICATES",
    "DERIVED_CELLS",
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "generate_property_rows",
    "summarize_properties",
]
