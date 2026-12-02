r"""The ``replicate_variance`` family of ``replicate-weight-tmle`` (X2 S1).

Each key fits one *part* of one draw of a cell (:func:`tests.studies.replicate_weight_tmle.parts`)
and writes the rows of that part's arms (:func:`tests.studies.replicate_weight_tmle.fit_rows`).
Every part of ``(cell, replicate)`` reads the same sample, ``stream_seed(STUDY, "property", cell,
replicate)``; the pilot reads the ``"pilot"`` stream and a smoke any other. A part that raises
is a lost key: it costs that part's cells one replicate and no other part's.

**Gated** (:func:`replicate_variance_verdicts`, the rule :func:`replicate_rule`):

* each positive arm: G0, the shown draws' SE-ratio 99% bootstrap interval inside
  :math:`[0.93, 1.07]`; G1, the exact 99% lower end of all-draw coverage at :math:`t(\nu)`
  at least 0.90, a withheld or lost draw a miss; G2, the bias within 0.25 empirical SD;
* each paired control (:data:`~tests.studies.replicate_weight_tmle.CONTROLS`): the paired
  ratio of its mean SE over its positive arm's, on the draws both show, against its own side
  and threshold;
* the bias control UW: the 99% interval of the bias wholly beyond 0.5 empirical SD.

**Reported**: normal-reference coverage, the simultaneous band's coverage, the mean df beside
the declared one, the expected SE ratio :math:`c_4(\nu)`, the draws with a withheld interval
and their share's exact 99% upper end, and A31m's paired (L)/(R) BRR ratio. R0 and every
other ``diagnostic`` row state no verdict.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import replicate_weight_tmle as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.inference import Interval, clopper_pearson
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    PropertyCell,
    paired_se_ratio_interval,
    ratio_intervals,
    se_ratio_interval,
)
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAMILY: Final[str] = study.FAMILY

#: One key per part of a draw: ``(cell, replicate, part, budget, stream)``.
Key = tuple[str, int, str, "int | None", str]

#: The summary columns the family adds.
COLUMNS: Final[tuple[str, ...]] = (
    "shown_draws",
    "paired_se_ratio",
    "paired_se_ratio_ci_lower",
    "paired_se_ratio_ci_upper",
    "withheld_draws",
    "withheld_share",
    "withheld_share_ci_upper",
    "coverage_normal",
    "band_coverage",
    "mean_reference_df",
    "declared_df",
    "reference_se_ratio",
    "reference_allowance",
    "g0_gated",
)


def _pairs() -> tuple[tuple[str, str], ...]:
    out = []
    for cell in study.CELLS.values():
        for arm in cell.arm_names(study.CONTROL):
            if arm in study.CONTROLS:
                out.append(
                    (
                        study.cell_name(cell.name, arm),
                        study.cell_name(cell.name, study.CONTROLS[arm][0]),
                    )
                )
    return tuple(out)


#: Each paired control with its positive arm (the rule's ``pair`` groups).
PROPERTY_GROUPS: Final[dict[str, tuple[tuple[str, ...], ...]]] = {FAMILY: _pairs()}


def arm_of(cell: str) -> str:
    """The arm of a published cell name."""
    return cell.split("__", 1)[1]


def cell_of_name(cell: str) -> study.Cell:
    """The design cell of a published cell name."""
    return study.CELLS[cell.split("__", 1)[0]]


# ------------------------------------------------------------------------------ cells, keys


@dataclass(frozen=True)
class CellLaw:
    """The survey law a cell draws, named by the cell, with the law's exact truths.

    Every cell draws the one law of :mod:`tests.studies.replicate_weight_laws` on its own
    layout and its own seed stream, so each cell is its own named law; the truths do not depend
    on the layout (:func:`~tests.studies.replicate_weight_laws.truths`).
    """

    name: str

    def truth(self) -> Mapping[str, float]:
        return study.TRUTHS


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every published property cell, with its role, size, requested replicates and law."""
    out = []
    for cell in study.CELLS.values():
        for arm, role in cell.arms:
            out.append(
                PropertyCell(
                    property=FAMILY,
                    cell=study.cell_name(cell.name, arm),
                    dgp=CellLaw(cell.name),
                    outcome_learner=lambda: None,
                    treatment_learner=lambda: None,
                    n=cell.n,
                    replicates=cell.replicates,
                    seed=study.draw_seed(cell.name, 0),
                    role=role,
                    estimand=study.TARGET,
                )
            )
    return tuple(out)


def keys(
    budget: int | None = None,
    stream: str = "property",
    cells: Sequence[str] | None = None,
    plan: Mapping[tuple[str, str], tuple[int, int]] | None = None,
    shard: int | None = None,
) -> list[Key]:
    """Every key of the grid, each cell's replicates capped at ``budget``.

    A pilot's ``plan`` instead names each part's draw range ``(start, stop)``; its keys carry
    ``stop`` as their budget, so a row's requested count is its part's planned draws. ``shard``
    keeps the keys of that shard's cells (:data:`~tests.studies.replicate_weight_tmle.SHARD_PLAN`),
    in the unsharded order.
    """
    out: list[Key] = []
    if shard is not None:
        if plan is not None:
            raise ValueError("a pilot plan is not sharded")
        mine = set(study.shard_cells(shard))
        chosen = study.CELLS if cells is None else cells
        return keys(budget, stream, [name for name in chosen if name in mine])
    if plan is not None:
        for (name, part), (start, stop) in plan.items():
            for replicate in range(start, stop):
                out.append((name, replicate, part, stop, stream))
        return out
    for name in study.CELLS if cells is None else cells:
        cell = study.CELLS[name]
        for replicate in range(study.requested(cell, budget)):
            for part in study.parts(cell):
                out.append((name, replicate, part, budget, stream))
    return out


def _draw(key: Key) -> pd.DataFrame:
    name, replicate, _, _, stream = key
    return study.draw(study.CELLS[name], study.draw_seed(name, replicate, stream))


def _cells_of(key: Key) -> list[str]:
    name, _, part, _, _ = key
    cell = study.CELLS[name]
    return [f"{FAMILY}/{study.cell_name(name, arm)}" for arm, _ in study.part_arms(cell, part)]


def _cell_of(key: Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: Key) -> int:
    return key[1]


def _fit_key(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    name, replicate, part, budget, stream = key
    return study.fit_rows(name, replicate, part, frame, budget=budget, stream=stream)


def _timed(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    import time

    start = time.process_time()
    rows = _fit_key(key, frame)
    seconds = time.process_time() - start
    for index, row in enumerate(rows):
        row["cpu_seconds"] = seconds if index == 0 else 0.0
        row["part"] = key[2]
    return rows


def generate_property_rows(
    *,
    n_jobs: int = STUDY_JOBS,
    budget: int | None = None,
    stream: str = "property",
    timed: bool = False,
    cells: Sequence[str] | None = None,
    plan: Mapping[tuple[str, str], tuple[int, int]] | None = None,
    shard: int | None = None,
) -> pd.DataFrame:
    """Fit every property key; ``budget`` caps each cell for a pilot or a smoke.

    A declared run (``budget=None`` on the ``"property"`` stream) refuses until the pilot is
    read into the declaration (:data:`~tests.studies.replicate_weight_tmle.PILOT_READ`).
    ``shard`` fits only that shard's keys (:func:`keys`).
    """
    if plan is not None and stream == "property":
        raise RuntimeError("a pilot plan never reads the declared run's property stream")
    if budget is None and plan is None and stream == "property" and not study.PILOT_READ:
        raise RuntimeError(
            f"{STUDY.slug} is declared and not sized: run the pilot "
            "(python -m tests.studies.replicate_weight_tmle_pilot), commit it, and set "
            "PILOT_READ with the levers and R it reads before a declared run"
        )
    outcomes = fit_properties(
        keys(budget, stream, cells, plan, shard),
        _timed if timed else _fit_key,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
    )
    rows = pd.DataFrame([row for outcome in outcomes for row in outcome])
    timing = study.TIMING_COLUMNS if timed else ()
    return rows.reindex(columns=[*REPLICATE_COLUMNS, *study.EXTRA_COLUMNS, *timing]).sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


# ----------------------------------------------------------------------------- verdicts


def _shown(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.loc[pf.shown_mask(rows)]


def _aligned(first: pd.DataFrame, second: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two cells read on the draw range they share.

    A pilot plan fits a control's part further than its pair's (A31m's shared-point (L) draws
    past its (R) draws); the pair is then read on the first draws of the shorter one, whose
    requested count both take. A declared run requests every part alike and passes unchanged.
    """
    a = int(first["requested_replicates"].iloc[0])
    b = int(second["requested_replicates"].iloc[0])
    if a == b:
        return first, second
    common = min(a, b)

    def cut(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[frame["replicate"] < common].assign(requested_replicates=common)

    return cut(first), cut(second)


def replicate_variance_verdicts(
    summary: pd.DataFrame, rows: pd.DataFrame, record: StudyRecord
) -> None:
    """The positive, control and reported readings of every ``replicate_variance`` cell.

    Updates ``summary`` in place. The SE ratios read the shown draws; coverage and bias read
    every draw, as the shared summary computed them, so a withheld draw is a miss.
    """
    margins = record.margins
    oracle = study.committed_oracle()
    family = summary["property"] == FAMILY
    by_cell = {
        str(cell): group for cell, group in rows.loc[rows["property"] == FAMILY].groupby("cell")
    }
    index_of = {str(summary.loc[i, "cell"]): i for i in summary.index[family.to_numpy()]}
    for cell, index in index_of.items():
        group = by_cell[cell]
        shown = _shown(group)
        spec = cell_of_name(cell)
        arm = arm_of(cell)
        nu = study.declared_df(spec, arm)
        summary.loc[index, "shown_draws"] = len(shown)
        summary.loc[index, "declared_df"] = nu
        if spec.gated and summary.loc[index, "role"] == study.POSITIVE:
            summary.loc[index, "g0_gated"] = float(cell not in study.G0_REPORTING_ONLY)
            reference, _, allowance = study.reference_of(spec.name, arm, oracle)
            summary.loc[index, "reference_se_ratio"] = reference
            summary.loc[index, "reference_allowance"] = allowance
        summary.loc[index, "mean_reference_df"] = float(group["reference_df"].mean())
        withheld = int(group["withheld"].sum())
        summary.loc[index, "withheld_draws"] = withheld
        summary.loc[index, "withheld_share"] = withheld / len(group)
        summary.loc[index, "withheld_share_ci_upper"] = clopper_pearson(
            withheld, len(group), confidence_level=margins.confidence_level
        ).high
        summary.loc[index, "coverage_normal"] = float(group["covered_normal"].mean())
        band = pd.to_numeric(group["band_covered"], errors="coerce")
        summary.loc[index, "band_coverage"] = float(band.mean()) if band.notna().any() else math.nan
        if len(shown) >= 2:
            ratio = se_ratio_interval(
                shown,
                replicates=margins.bootstrap_replicates,
                confidence_level=margins.confidence_level,
                seed=stream_seed(record, FAMILY, cell),
            )
            summary.loc[index, "se_ratio"] = float(
                shown["std_error"].mean() / shown["estimate"].std(ddof=1)
            )
            summary.loc[index, "se_ratio_ci_lower"] = ratio.low
            summary.loc[index, "se_ratio_ci_upper"] = ratio.high
        else:
            summary.loc[index, ["se_ratio", "se_ratio_ci_lower", "se_ratio_ci_upper"]] = np.nan

    def paired(control: str, positive: str) -> Any:
        numerator, denominator = _aligned(by_cell[control], by_cell[positive])
        numerator, denominator = _shown(numerator), _shown(denominator)
        both = np.intersect1d(numerator["replicate"], denominator["replicate"])
        if len(both) < 2:
            return None
        # Withheld draws were dropped above, so the requested and failed counts no longer
        # describe these rows; the paired interval reads only the shared, shown draws.
        accounting = ["requested_replicates", "failed_replicates"]
        return paired_se_ratio_interval(
            numerator.loc[numerator["replicate"].isin(both)].drop(
                columns=accounting, errors="ignore"
            ),
            denominator.loc[denominator["replicate"].isin(both)].drop(
                columns=accounting, errors="ignore"
            ),
            replicates=margins.bootstrap_replicates,
            confidence_level=margins.confidence_level,
            seed=stream_seed(record, FAMILY, control),
        )

    positives_of: dict[str, str] = {group[0]: group[1] for group in PROPERTY_GROUPS[FAMILY]}
    for cell, index in index_of.items():
        role = str(summary.loc[index, "role"])
        arm = arm_of(cell)
        if role == study.POSITIVE:
            ratio = Interval(
                float(summary.loc[index, "se_ratio_ci_lower"]),
                float(summary.loc[index, "se_ratio_ci_upper"]),
            )
            # A reporting-only arm waives only G0's inside-the-band requirement; its defect
            # clause still gates (design reviews 4 and 5).
            if cell in study.G0_REPORTING_ONLY:
                reference, _, allowance = study.reference_of(cell_of_name(cell).name, arm, oracle)
                g0 = not study.g0_defect(
                    {"se_ratio_ci_lower": ratio.low, "se_ratio_ci_upper": ratio.high},
                    reference,
                    allowance,
                )
            else:
                g0 = ratio.within(*margins.calibration_se_ratio)
            passed = bool(
                g0
                and summary.loc[index, "coverage_ci_lower"] >= margins.coverage_floor
                and summary.loc[index, "bias_equivalent"]
            )
        elif role == study.CONTROL and arm == study.UNWEIGHTED_ARM:
            floor = 2.0 * float(summary.loc[index, "bias_margin"])
            low = float(summary.loc[index, "bias_ci_lower"])
            high = float(summary.loc[index, "bias_ci_upper"])
            passed = bool(low >= floor or high <= -floor)
        elif role == study.CONTROL:
            result = paired(cell, positives_of[cell])
            if result is None:
                passed = False
            else:
                summary.loc[index, "paired_se_ratio"] = result.ratio
                summary.loc[index, "paired_se_ratio_ci_lower"] = result.interval.low
                summary.loc[index, "paired_se_ratio_ci_upper"] = result.interval.high
                passed = control_passes(arm, result.interval)
        else:
            passed = True
        summary.loc[index, "passed"] = passed
        summary.loc[index, "property_passed"] = passed


def control_passes(arm: str, interval: Interval) -> bool:
    """A paired control's rule on its ratio interval (:data:`~study.CONTROLS`)."""
    _, side, threshold = study.CONTROLS[arm]
    if side == "below":
        return bool(interval.high < threshold)
    if side == "at_least":
        return bool(interval.low >= threshold)
    return bool(interval.low > threshold)


def _kind(arm: str) -> pf.Applies:
    return lambda ctx, row: arm_of(str(row["cell"])) == arm and str(row["role"]) == study.CONTROL


def _seed(ctx: pf.Context, row: pd.Series) -> int:
    return stream_seed(ctx.record, FAMILY, str(row["cell"]))


def _shown_se_ratio_clause(name: str) -> pf.Clause:
    """S5 over the shown draws: the SE-ratio interval inside the calibration band.

    The lost count is read off the unfiltered cell, then the withheld rows are dropped, as
    the verdict reads them; a cell with fewer than two shown draws returns its complete-case
    reading.
    """
    judge = pf.band_judge(lambda ctx: ctx.margins.calibration_se_ratio)

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return judge(
            ctx, row, Interval(float(row["se_ratio_ci_lower"]), float(row["se_ratio_ci_upper"]))
        )

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        group = ctx.cell(row["property"], row["cell"])
        k = int(group["requested_replicates"].iloc[0]) - len(group)
        shown = _shown(group)
        if len(shown) < 2:
            return [(pf.SHOWN_TOO_FEW, read(ctx, row))]
        out = []
        for label, frame in pf.se_ratio_sets(shown, k, truth_varies=False):
            interval = ratio_intervals(
                frame,
                replicates=ctx.margins.bootstrap_replicates,
                confidence_level=ctx.margins.confidence_level,
                seed=_seed(ctx, row),
            )["se_ratio"]
            out.append((label, judge(ctx, row, interval)))
        return out

    return pf.Clause(name, "S5", pf.roles(study.POSITIVE), read, candidates)


def _control_judge(arm: str) -> pf.Judge:
    _, side, threshold = study.CONTROLS[arm]
    if side == "below":
        return pf.below_judge(lambda ctx: threshold)
    if side == "at_least":
        return pf.floor_judge(lambda ctx: threshold)
    return pf.above_judge(lambda ctx: threshold)


def replicate_rule() -> pf.FamilyRule:
    """The declared rule of :func:`replicate_variance_verdicts`, clause by clause."""
    paired = tuple(
        pf.paired_se_ratio_clause(
            f"paired {arm.replace('_', ' ')} se ratio {side.replace('_', ' ')} {threshold}",
            judge=_control_judge(arm),
            seed=_seed,
            applies=_kind(arm),
            shown_only=True,
        )
        for arm, (_, side, threshold) in study.CONTROLS.items()
    )
    return pf.FamilyRule(
        families=frozenset({FAMILY}),
        shared="replicate_variance_verdicts",
        clauses=(
            _shown_se_ratio_clause("G0 shown se ratio in calibration band"),
            pf.proportion_clause(
                "G1 coverage floor",
                statistic="S2",
                judge=pf.floor_judge(lambda ctx: ctx.margins.coverage_floor),
                applies=pf.roles(study.POSITIVE),
            ),
            pf.bias_clause(
                "G2 bias equivalent", kind="equivalent", applies=pf.roles(study.POSITIVE)
            ),
            *paired,
            pf.bias_clause(
                "unweighted bias at least half an sd",
                kind="beyond",
                applies=_kind(study.UNWEIGHTED_ARM),
                margin=lambda ctx, row: 2.0 * float(row["bias_margin"]),
                strict=False,
            ),
        ),
    )


PROPERTY_RULES = (replicate_rule(),)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The shared summary, then the family's verdicts and readings."""
    summary, rates = apply_shared_verdicts(rows, STUDY, extra_columns=COLUMNS, rate_labels=())
    replicate_variance_verdicts(summary, rows, STUDY)
    return finish(summary, rates)


def synthetic_columns(cell: PropertyCell, rng: Any) -> dict[str, Any]:
    """The extra columns of a property differential's synthetic row: a shown interval."""
    del rng
    spec = cell_of_name(cell.cell)
    return {
        "withheld": 0,
        "trigger": "",
        "reference_df": study.declared_df(spec, arm_of(cell.cell)),
        "failed_refits": 0,
        "covered_normal": 1,
        "band_covered": math.nan,
        "psus": spec.psus,
    }


#: The property differential's declared size: each cell capped at this many replicates, on
#: :func:`differential_cells` only. The design cells it reads hold every clause of the rule:
#: the (L) and (R) positives and the four controls of A31, the recalibration control of P, and
#: the bias control UW. At 2,000 synthetic draws a positive's G0 interval can sit inside the
#: band, so a bias perturbation can decide G2 alone; at 200 it cannot.
DIFFERENTIAL_BUDGET: Final[int] = 2_000
DIFFERENTIAL_DESIGN_CELLS: Final[tuple[str, ...]] = ("A31", "A31m", "P", "UW")


def differential_cells() -> frozenset[str]:
    """The ``family/cell`` names of :data:`DIFFERENTIAL_DESIGN_CELLS`, whole design cells."""
    return frozenset(
        f"{FAMILY}/{study.cell_name(name, arm)}"
        for name in DIFFERENTIAL_DESIGN_CELLS
        for arm in study.CELLS[name].arm_names()
    )


#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
FAILURE_BOUND: Final[float] = study.FAILURE_BOUND
#: The families whose published SE ratio reads the shown draws only: a withheld refit keeps its
#: row but not its estimate's spread (``replicate_variance_verdicts``).
SE_RATIO_SHOWN_FAMILIES: Final[frozenset[str]] = frozenset({FAMILY})

__all__: Sequence[str] = (
    "PROPERTY_GROUPS",
    "PROPERTY_RULES",
    "declared_cells",
    "generate_property_rows",
    "keys",
    "replicate_rule",
    "replicate_variance_verdicts",
    "summarize_properties",
)
