"""X316 wave A coverage control. Only the two released endpoints move.

Store the source interval in lower/upper on both arms. The replicate key is
shared by construction, including when a single fit loses its whole vector.
Validate persisted draws separately from verdicts so the harness can perturb
the indicators independently in its differential tests.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from math import isfinite, sqrt

import numpy as np
import pandas as pd

from tests.studies.curve_levels import Design, Level
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell, require_accounted
from tests.studies.evidence.registry import Margins

FAMILY = "curve_level_displaced_interval"
EXTRA_COLUMNS = ("lower", "upper", "displacement", "shifted_lower", "shifted_upper")
_SOURCE = "interval_calibration"


def label(level: Level) -> str:
    """Wave A uses one cause and distinct plan names even for aliased risks."""
    if level.cause != 0 or level.kind != "wald":
        raise ValueError("expected a wave A Wald risk")
    return f"{level.plan}_t{level.visit}"


def source_cell(level: Level) -> str:
    return f"{label(level)}__correctly_specified"


def control_cell(level: Level) -> str:
    return f"{label(level)}__displaced_control"


def derived_cells(design: Design) -> dict[str, tuple[str, ...]]:
    """Append these edges to each calibration arm's other derived controls."""
    edges = {
        f"{_SOURCE}/{source_cell(level)}": (f"{FAMILY}/{control_cell(level)}",)
        for level in design.levels
    }
    if not edges or len(edges) != len(design.levels):
        raise ValueError("expected distinct wave A levels")
    return edges


def declared_cells(positive_cells: Iterable[PropertyCell]) -> tuple[PropertyCell, ...]:
    """Inherit the law, target, sample, budget and seed of each paired positive."""
    cells = []
    for source in positive_cells:
        if (
            source.property != _SOURCE
            or source.role != "positive"
            or not source.cell.endswith("__correctly_specified")
        ):
            raise ValueError(f"expected a calibration positive, got {source.cell}")
        name = source.cell.removesuffix("__correctly_specified") + "__displaced_control"
        cells.append(replace(source, property=FAMILY, cell=name, role="control"))
    return tuple(cells)


def controls(rows: pd.DataFrame, design: Design) -> pd.DataFrame:
    """Derive the controls before failure stamping, without refitting or reconstructing CIs."""
    frames = []
    positives = rows.loc[(rows["property"] == _SOURCE) & (rows["role"] == "positive")]
    if set(positives["cell"]) != {source_cell(level) for level in design.levels}:
        raise ValueError("unexpected calibration positive cells")
    for level in design.levels:
        base = positives.loc[positives["cell"] == source_cell(level)]
        shift = 2 * level.efficiency_sd / sqrt(design.n)
        lower, upper = base["lower"], base["upper"]
        if (
            not isfinite(shift)
            or shift <= 0
            or base["replicate"].duplicated().any()
            or not (base["n"] == design.n).all()
            or not np.isfinite(base[["estimate", "std_error", "lower", "upper"]].to_numpy()).all()
            or not (base["std_error"] > 0).all()
            or not np.allclose(base["truth"], level.truth, rtol=1e-13, atol=1e-13)
            or not (lower < upper).all()
            or not (base["covered"] == base["truth"].between(lower, upper)).all()
            or not (base["rejected"] == ((lower > 0) | (upper < 0))).all()
        ):
            raise ValueError(f"invalid calibration source for {level.name}")
        low, high = lower + shift, upper + shift
        if not np.allclose(high - low, upper - lower, atol=1e-14, rtol=1e-14):
            raise ValueError(f"displacement changed interval width for {level.name}")
        frames.append(
            base.loc[:, [*REPLICATE_COLUMNS, "lower", "upper"]].assign(
                property=FAMILY,
                cell=control_cell(level),
                role="control",
                displacement=shift,
                shifted_lower=low,
                shifted_upper=high,
                covered=base["truth"].between(low, high).astype(int),
                rejected=((low > 0) | (high < 0)).astype(int),
            )
        )
    return pd.concat(frames, ignore_index=True)


def validate_artifact(
    rows: pd.DataFrame, design: Design, records: pd.DataFrame | None = None
) -> None:
    """Check the full stamped record, including failures, against regenerated pairs."""
    require_accounted(rows)
    pf.reconcile(rows, records, derived=derived_cells(design))
    expected = controls(rows, design)
    actual = rows.loc[rows["property"] == FAMILY, expected.columns]
    keys = ["cell", "replicate"]
    expected = expected.sort_values(keys, ignore_index=True)
    actual = actual.sort_values(keys, ignore_index=True)
    # The copied values and binary flags must coincide exactly. Re-evaluation
    # of the law SD on a different numerical stack can move the last digits.
    derived = list(EXTRA_COLUMNS[2:])
    copied = expected.columns.difference(derived)
    low, high = actual["shifted_lower"], actual["shifted_upper"]
    if (
        len(actual) != len(expected)
        or actual.isna().any().any()
        or not (actual[copied] == expected[copied]).all().all()
        or not (actual["covered"] == actual["truth"].between(low, high)).all()
        or not (actual["rejected"] == ((low > 0) | (high < 0))).all()
        or not np.allclose(high - low, actual["upper"] - actual["lower"], rtol=1e-14, atol=1e-14)
        or not np.allclose(actual[derived], expected[derived], rtol=1e-13, atol=1e-14)
    ):
        raise ValueError("displaced intervals disagree with paired calibration rows")


def displaced_verdicts(summary: pd.DataFrame, margins: Margins) -> None:
    """Apply after shared summaries and before finish, separately for every risk."""
    mask = summary["property"] == FAMILY
    if not (summary.loc[mask, "role"] == "control").all():
        raise ValueError("displaced intervals must be controls")
    summary.loc[mask, "passed"] = (
        summary.loc[mask, "coverage_ci_upper"] < margins.calibration_coverage[0]
    )


PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({FAMILY}),
        shared="displaced_verdicts",
        clauses=(
            pf.proportion_clause(
                "displaced coverage below band",
                statistic="S2",
                judge=pf.below_judge(lambda ctx: ctx.margins.calibration_coverage[0]),
                applies=pf.every,
            ),
        ),
    ),
)
