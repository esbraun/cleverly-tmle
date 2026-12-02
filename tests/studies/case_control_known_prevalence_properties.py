"""Repeated-sampling properties of ``case-control-known-prevalence`` (X7 study S2).

Each property sample of a design fits every arm of that design
(:data:`~tests.studies._case_control_known_prevalence_law.ARMS`):

``interval_calibration``
    The twelve gated cells (:data:`~tests.studies.case_control_known_prevalence.
    CALIBRATION_LABELS`), each with its shrunken-SE and noise controls derived from its own rows;
    on design I the i.i.d.-row arm (``ey1`` and ``ey0`` gated ``inflated_se_control`` cells,
    ``ate`` and ``rr`` reported diagnostics); and on design II the own-weights i.i.d.-row witness
    (every target a reported diagnostic).
``design_bias``
    The unweighted arm of design I on every target, and design II's design-I-weights arm on the
    targets :data:`~tests.studies.case_control_known_prevalence.DESIGN_II_BIAS_GATED` gates.

``rr`` is read on the log scale in every row. A property sample's seed is ``stream_seed(record,
"property_sample", "interval_calibration", design, replicate)`` and its fit seed the same tuple
with ``"fit_seed"`` first. Sizing is that of ``two-phase-tmle``, through the shared
:func:`~tests.studies.mtp_study_tools.calibration_count`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS
from tests.studies import _case_control_known_prevalence_law as law
from tests.studies import case_control_known_prevalence as study
from tests.studies import mtp_study_tools as tools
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

#: The calibration samples per design. Declared at 3,600, the count at target of twelve cells
#: at the shared spread constant; set before the declared run from the pilot
#: (``tests/studies/case_control_known_prevalence_pilot.csv``) by :func:`calibration_count`.
CALIBRATION_REPLICATES = 3_600
#: The absolute ceiling, fixed before the pilot, as in ``two-phase-tmle``.
CALIBRATION_REPLICATES_CEILING = 6_000


def calibration_count(
    se_ratios: Mapping[str, float], implied_c: Mapping[str, float]
) -> dict[str, Any]:
    """The declared count from the pilot, at :data:`CALIBRATION_REPLICATES_CEILING`.

    :func:`~tests.studies.mtp_study_tools.calibration_count`: the count at target of the cells of
    ``se_ratios`` at the larger of the shared and the pilot's spread constant, with each cell's
    plug-in pass probability reported.
    """
    return tools.calibration_count(se_ratios, implied_c, CALIBRATION_REPLICATES_CEILING)


#: The power a design-II bias target needs to be a gated control.
DESIGN_II_POWER_FLOOR = 0.90
#: The smallest measured pilot ``|bias| / SD`` of a gated design-II bias control: the 0.31
#: that power 0.90 at 3,600 needs, plus 0.14: over six MC SEs (``1 / sqrt(2,000)``) of the
#: 2,000-draw pilot it is read on.
DESIGN_II_MEASURED_FLOOR = 0.45


def design_ii_bias_gated(bias: float, sd: float, replicates: int) -> bool:
    """Whether design II's exact bias over the arm's SD makes a target a gated control."""
    size = abs(float(bias)) / float(sd)
    margin = STUDY.margins.standardized_bias
    return tools.necessity_power(size, replicates, margin=margin) >= DESIGN_II_POWER_FLOOR


SHRUNKEN_SE_FACTOR = 0.70
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))
FAILURE_BOUND = study.FAILURE_BOUND
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
DERIVED_CELLS = calibration_derived(study.CALIBRATION_LABELS, positive_suffix=study.POSITIVE)

_Key = tuple[tuple[str, str, int, int, int, int, int]]


def _draw(key: _Key) -> pd.DataFrame:
    _, design, _, n, _, sample_seed, _ = key[0]
    return law.draw(design, n, sample_seed)


def _design_cells(design: str) -> list[str]:
    marker = f"_{design}_"
    return [
        f"{name}/{cell}"
        for name, cells in PROPERTY_CELLS.items()
        for cell in cells
        if marker in cell
    ]


def _cells_of(key: _Key) -> list[str]:
    """Every ``property/cell`` one sample writes, derived controls included."""
    return _design_cells(key[0][1])


def _placement(arm: str, design: str, target: str) -> tuple[str, str, str]:
    """``(property, cell, role)`` of one arm's target on one design."""
    diagnostic = property_verdicts.DIAGNOSTIC_ROLE
    if arm == study.PRIMARY_ARM:
        return FAMILY, f"{study.cell_label(arm, design, target)}__{study.POSITIVE}", "positive"
    if arm == "iid_rows":
        role = "control" if study.IID_GATED[design, target] else diagnostic
        return FAMILY, study.iid_cell(design, target), role
    if arm == "unweighted":
        return study.BIAS, study.unweighted_cell(design, target), "control"
    if arm == "own_weights_iid":
        role = "control" if study.OWN_WEIGHTS_GATED[target] else diagnostic
        return FAMILY, study.own_weights_cell(target), role
    if arm == "design_i_weights":
        where, cell = study.design_ii_cell(target)
        return where, cell, "control" if where == study.BIAS else diagnostic
    raise KeyError(f"case-control-known-prevalence has no arm {arm!r}")


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    _, design, replicate, n, requested, _, fit_seed = key[0]
    kind, _ = law.DESIGNS[design]
    rows = []
    for arm in law.ARMS[kind]:
        result = law.fit(arm, design, frame, fit_seed)
        for target in law.TARGETS:
            prop, cell, role = _placement(arm, design, target)
            estimate = result.estimates[target]
            row = replicate_row(
                property_name=prop,
                cell=cell,
                role=role,
                replicate=replicate,
                n=n,
                requested=requested,
                truth=law.TRUTH[target],
                estimate=estimate,
                alpha=STUDY.margins.alpha,
            )
            # The interval and its coverage are scale-free; the spread is read on the scale
            # the standard error is reported on.
            row["estimate"] = study.inference_value(target, estimate)
            row["truth"] = law.log_scale(target, law.TRUTH[target])
            rows.append(row)
    return rows


def _payloads(record: StudyRecord, replicates: int) -> list[_Key]:
    out = []
    for design in law.DESIGNS:
        for replicate in range(replicates):
            sample_seed, fit_seed = (
                stream_seed(record, stream, FAMILY, design, replicate)
                for stream in ("property_sample", "fit_seed")
            )
            out.append(
                ((FAMILY, design, replicate, CALIBRATION_N, replicates, sample_seed, fit_seed),)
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
    return rows.loc[:, list(REPLICATE_COLUMNS)]


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The calibration verdict of each cell and the bias verdict of each control."""
    summary, rates = apply_shared_verdicts(rows, STUDY, extra_columns=(), rate_labels=())
    calibration_verdicts(
        summary, margins=STUDY.margins, efficiency_band=None, positive_suffix=study.POSITIVE
    )
    bias_role_verdicts(summary, families=(study.BIAS,))
    return finish(summary, rates)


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
