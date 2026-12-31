"""The interval audit of bounded means: committed rows read under the normal-reference logit interval.

The package forms the interval of an unclustered mean of a yes/no outcome on the logit scale,
and withholds it when an arm the mean reads holds one outcome value (``constant_arm_cell_plugin``)
or when the mean sits on or outside its range (``out_of_range_plugin``).  A contrast that reads
such a mean inherits the withholding.  The original studies used the identity interval. The regenerated
rows already carry the package interval, including its finite-sample reference. The historical
column suffix ``_shipped`` denotes the normal-reference logit calculation throughout this audit.
It isolates the scale change and cannot recover a fit-specific t quantile from a standard error.

The logit interval and its test are deterministic functions of ``estimate``, ``std_error`` and
the null, so each bounded-mean row is recomputed here with no refit.  The constant-cell trigger
reads the data, and each study's draws are deterministic in their seeds, so :data:`AUDITS` names a
scan that regenerates every committed replicate's sample, fits nothing, and lists the rows whose
estimate reads a constant arm cell.  Each audited study commits ``interval-audit.parquet`` beside
its rows, in the Parquet row format of its other row files: one record per bounded-mean row and per withheld row, with the committed and shipped
``covered`` and ``rejected``.  ``tests/unit/test_interval_audit.py`` recomputes every shipped
column from the record and every committed column from the study's row files.

The committed summaries describe the study's own intervals. Write or refresh an audit file with::

    python -m tests.studies.evidence.interval_audit canonical-stratified-tmle

The screen (``tests/canonical/interval-audit-screen.csv``) holds one row per registered study.
It recomputes, from the committed rows, every group that could be a bounded mean (a superset),
counts the groups whose coverage moves under the normal-reference logit interval, and names the groups whose
exact coverage interval changes side of a coverage gate.  Each such flip is audited here or
explained in :data:`SCREEN_REASONS`, and the fast tier recomputes every row, so a new study or
a new cell cannot pass unscreened.  The screen also counts each study's
``simultaneous_coverage/*__pointwise_joint_control`` cells: they are not gated, and their
pointwise reading moves to the logit scale for a bounded-mean family on the next run.  Refresh
it with::

    python -m tests.studies.evidence.interval_audit --screen
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

from cleverly.utils.quantiles import beta_quantile
from tests.studies.evidence.manifest import (
    read_row_columns,
    read_rows,
    row_file_exists,
    row_schema,
    write_rows,
)
from tests.studies.evidence.registry import ROOT, StudyRecord, registered
from tests.studies.evidence.verification import read_cells

#: The audit file's name inside a study's artefact directory.
AUDIT_FILE = "interval-audit.parquet"

#: The committed values a record is computed from.  The file leaves them out, and :func:`read`
#: joins them back from the study's row files, so each record stays tied to the committed rows.
VALUES = ("estimate", "std_error", "truth", "covered_committed", "rejected_committed")

#: The text columns of an audit record.
TEXT = ("source", "implementation", "scenario", "estimand", "property", "cell", "trigger", "scale")

#: The columns of an audit record, in order.
COLUMNS = (
    "source",
    "implementation",
    "scenario",
    "estimand",
    "property",
    "cell",
    "replicate",
    "estimate",
    "std_error",
    "truth",
    "covered_committed",
    "rejected_committed",
    "trigger",
    "scale",
    "covered_shipped",
    "rejected_shipped",
)

#: The withheld triggers, as the two parameter statuses name them.
CONSTANT_ARM_CELL = "constant_arm_cell"
OUT_OF_RANGE = "out_of_range"

#: A scan's record of a withheld row: ``("truth", scenario, estimand, replicate)`` or
#: ``("property", property, cell, replicate)``.
Withheld = tuple[str, str, str, int]


@dataclass(frozen=True)
class Audit:
    """What one study's audit reads.

    Parameters
    ----------
    truth : mapping of str to tuple of str
        Scenario to the bounded-mean estimands of the package implementation's truth rows.
    cells : tuple of str
        The ``property/cell`` names whose rows are a bounded mean under the package interval.
    scan : callable or None
        Returns every row the constant-arm-cell trigger withholds, means and the contrasts that
        read them alike, from the regenerated samples.
    """

    truth: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    cells: tuple[str, ...] = ()
    scan: Callable[[], list[Withheld]] | None = None


def logit_interval(
    estimate: Any, std_error: Any, *, alpha: float = 0.05, margin: Any = 0.0
) -> tuple[Any, Any]:
    """The audit interval of a bounded mean: the logit-scale normal interval mapped back.

    A fit under a declared stopping rule adds its remaining score ``margin`` to the half-width
    on the level scale, which the logit map carries by the slope that carries the standard
    error (:meth:`~cleverly.inference.ParameterEstimate.residual_margin`).

    Parameters
    ----------
    estimate : array-like
        Estimates strictly inside ``(0, 1)``.
    std_error : array-like
        Their influence-curve standard errors.
    alpha : float, default=0.05
        One minus the level.
    margin : array-like, default=0.0
        The absolute remaining score of a fit under a declared stopping rule, else zero.

    Returns
    -------
    tuple of numpy.ndarray
        The lower and upper endpoints.
    """
    p = np.asarray(estimate, dtype=float)
    level = stats.norm.ppf(1.0 - alpha / 2.0) * np.asarray(std_error, dtype=float)
    half = (level + np.asarray(margin, dtype=float)) / (p * (1 - p))
    return expit(logit(p) - half), expit(logit(p) + half)


def logit_rejects(estimate: Any, std_error: Any, null: float, *, alpha: float = 0.05) -> Any:
    """Whether the normal-logit test rejects ``null``; a null on a bound always does."""
    p = np.asarray(estimate, dtype=float)
    if null <= 0.0 or null >= 1.0:
        return np.ones(len(p), dtype=bool)
    statistic = (logit(p) - logit(null)) * p * (1 - p) / np.asarray(std_error, dtype=float)
    return np.abs(statistic) > stats.norm.ppf(1.0 - alpha / 2.0)


def shipped(audit: pd.DataFrame, *, alpha: float = 0.05) -> pd.DataFrame:
    """``trigger``, ``scale``, ``covered_shipped`` and ``rejected_shipped`` of audit records.

    A record whose ``trigger`` is already ``constant_arm_cell`` keeps it.  Every other record is
    withheld as ``out_of_range`` when its estimate lies on or outside ``(0, 1)``, and otherwise
    takes the logit interval.  A withheld row is neither covered nor rejected, as the committed
    rows record a ``nan`` interval and p-value.  ``rejected`` is read against the default null 0
    only where the committed row recorded one.
    """
    out = audit.copy()
    p = out["estimate"].to_numpy(dtype=float)
    se = out["std_error"].to_numpy(dtype=float)
    truth = out["truth"].to_numpy(dtype=float)
    constant = out["trigger"].fillna("").to_numpy(dtype=str) == CONSTANT_ARM_CELL
    outside = ~((p > 0.0) & (p < 1.0)) & ~constant
    inside = ~(constant | outside)
    with np.errstate(divide="ignore", invalid="ignore"):
        low, high = logit_interval(np.where(inside, p, 0.5), se, alpha=alpha)
        rejects = logit_rejects(np.where(inside, p, 0.5), se, 0.0, alpha=alpha)
    out["trigger"] = np.where(constant, CONSTANT_ARM_CELL, np.where(outside, OUT_OF_RANGE, ""))
    out["scale"] = np.where(inside, "range_logit", "withheld")
    out["covered_shipped"] = (inside & (low <= truth) & (truth <= high)).astype(int)
    recorded = out["rejected_committed"].notna().to_numpy()
    rejected = (inside & rejects).astype(float)
    out["rejected_shipped"] = np.where(recorded, rejected, np.nan)
    return out


def _truth_records(record: StudyRecord, audit: Audit, withheld: set[Withheld]) -> pd.DataFrame:
    rows = read_rows(record.artifacts / "replicates.parquet")
    rows = rows.loc[rows["implementation"] == record.implementation]
    keep = np.zeros(len(rows), dtype=bool)
    for scenario, names in audit.truth.items():
        keep |= (rows["scenario"] == scenario).to_numpy() & rows["estimand"].isin(names).to_numpy()
    flagged = {
        (scenario, name, replicate)
        for kind, scenario, name, replicate in withheld
        if kind == "truth"
    }
    keys = list(zip(rows["scenario"], rows["estimand"], rows["replicate"], strict=True))
    hit = np.array([key in flagged for key in keys], dtype=bool)
    if len(flagged) != int(hit.sum()):
        raise ValueError(f"{record.slug}: a withheld truth row has no committed row")
    rows = rows.loc[keep | hit]
    hit = hit[keep | hit]
    return pd.DataFrame(
        {
            "source": "truth",
            "implementation": rows["implementation"].to_numpy(),
            "scenario": rows["scenario"].to_numpy(),
            "estimand": rows["estimand"].to_numpy(),
            "property": "",
            "cell": "",
            "replicate": rows["replicate"].to_numpy(dtype=int),
            "estimate": rows["estimate"].to_numpy(dtype=float),
            "std_error": rows["std_error"].to_numpy(dtype=float),
            "truth": rows["truth"].to_numpy(dtype=float),
            "covered_committed": rows["covered"].to_numpy(dtype=int),
            "rejected_committed": np.nan,
            "trigger": np.where(hit, CONSTANT_ARM_CELL, ""),
        }
    )


def _property_records(record: StudyRecord, audit: Audit, withheld: set[Withheld]) -> pd.DataFrame:
    path = record.artifacts / "property-replicates.parquet"
    if not audit.cells and not any(kind == "property" for kind, *_ in withheld):
        return pd.DataFrame(columns=COLUMNS)
    rows = read_rows(path)
    names = rows["property"] + "/" + rows["cell"]
    keep = names.isin(audit.cells).to_numpy()
    flagged = {
        (prop, cell, replicate) for kind, prop, cell, replicate in withheld if kind == "property"
    }
    keys = list(zip(rows["property"], rows["cell"], rows["replicate"], strict=True))
    hit = np.array([key in flagged for key in keys], dtype=bool)
    if len(flagged) != int(hit.sum()):
        raise ValueError(f"{record.slug}: a withheld property row has no committed row")
    rows = rows.loc[keep | hit]
    hit = hit[keep | hit]
    return pd.DataFrame(
        {
            "source": "property",
            "implementation": record.implementation,
            "scenario": "",
            "estimand": "",
            "property": rows["property"].to_numpy(),
            "cell": rows["cell"].to_numpy(),
            "replicate": rows["replicate"].to_numpy(dtype=int),
            "estimate": rows["estimate"].to_numpy(dtype=float),
            "std_error": rows["std_error"].to_numpy(dtype=float),
            "truth": rows["truth"].to_numpy(dtype=float),
            "covered_committed": rows["covered"].to_numpy(dtype=int),
            "rejected_committed": rows["rejected"].to_numpy(dtype=float),
            "trigger": np.where(hit, CONSTANT_ARM_CELL, ""),
        }
    )


def build(record: StudyRecord, audit: Audit) -> pd.DataFrame:
    """The audit records of one study, normal-logit columns included, in file order."""
    withheld = set(audit.scan()) if audit.scan is not None else set()
    parts = [
        frame
        for frame in (
            _truth_records(record, audit, withheld),
            _property_records(record, audit, withheld),
        )
        if len(frame)
    ]
    frame = pd.concat(parts, ignore_index=True)
    frame = shipped(frame, alpha=record.margins.alpha)
    return (
        frame.loc[:, list(COLUMNS)]
        .sort_values(
            ["source", "scenario", "estimand", "property", "cell", "replicate"], kind="stable"
        )
        .reset_index(drop=True)
    )


def read(record: StudyRecord) -> pd.DataFrame:
    """A study's committed audit file, with the committed values of each record joined back."""
    frame = read_rows(record.artifacts / AUDIT_FILE)
    frame[list(TEXT)] = frame[list(TEXT)].fillna("").astype(str)
    parts = []
    truth = frame.loc[frame["source"] == "truth"]
    if len(truth):
        rows = read_rows(record.artifacts / "replicates.parquet")
        rows = rows.rename(columns={"covered": "covered_committed"})
        rows["rejected_committed"] = np.nan
        keys = ["implementation", "scenario", "estimand", "replicate"]
        parts.append(truth.merge(rows[keys + list(VALUES)], on=keys, how="left", validate="1:1"))
    prop = frame.loc[frame["source"] == "property"]
    if len(prop):
        rows = read_rows(record.artifacts / "property-replicates.parquet")
        rows = rows.rename(
            columns={"covered": "covered_committed", "rejected": "rejected_committed"}
        )
        keys = ["property", "cell", "replicate"]
        parts.append(prop.merge(rows[keys + list(VALUES)], on=keys, how="left", validate="1:1"))
    joined = pd.concat(parts).sort_index()
    return joined.loc[:, list(COLUMNS)]


def coverage(frame: pd.DataFrame, column: str) -> pd.Series:
    """Coverage by row group: truth rows by scenario and estimand, property rows by cell."""
    key = np.where(
        frame["source"] == "truth",
        frame["scenario"] + "/" + frame["estimand"],
        frame["property"] + "/" + frame["cell"],
    )
    return frame.groupby(key)[column].mean()


# ------------------------------------------------------------------ the audited studies


#: The cell kinds of ``canonical-stratified-tmle`` whose rows carry the package interval.  The
#: derived calibration controls, the joint band cells and the hand-built ``marginal_fluctuation``
#: control form their own intervals, and the study's role metadata does not separate a
#: package-built control (``both_wrong``) from a hand-built one, so the kinds are declared.
STRATIFIED_PACKAGE_KINDS = frozenset(
    {
        "correctly_specified",
        "both_correct",
        "outcome_correct",
        "treatment_correct",
        "both_wrong",
        "stratified",
    }
)


def _stratified_cells(frame: pd.DataFrame) -> Iterator[tuple[int, int]]:
    """The ``(stratum, arm)`` cells of one stratified sample that hold one outcome value."""
    from cleverly.inference.influence import constant_outcome_cells

    for stratum in (0, 1, 2):
        rows = (frame["V"] == stratum).to_numpy()
        for arm in constant_outcome_cells(frame["Y"].to_numpy(), frame["A"].to_numpy(), rows):
            yield stratum, int(arm)


def stratified_truth_withheld(scenario: str, replicate: int) -> list[Withheld]:
    """The truth rows one replicate of ``canonical-stratified-tmle`` withholds."""
    from tests.studies import canonical_stratified_tmle as primary

    frame, _ = primary.draw_scenario(scenario, primary.STUDY.n, replicate)
    return [
        ("truth", scenario, name, replicate)
        for stratum, arm in _stratified_cells(frame)
        for name in (f"ey[{arm}][V={stratum}]", f"ate[V={stratum}]")
    ]


def stratified_property_withheld(key: Any) -> list[Withheld]:
    """The property rows one payload ``key`` of ``canonical-stratified-tmle`` withholds.

    A row is withheld when its label reads a constant cell's stratum and arm (a mean reads its
    own arm, a contrast both), its kind is in :data:`STRATIFIED_PACKAGE_KINDS`, and the study
    declares the cell.
    """
    from tests.studies import canonical_stratified_tmle as primary
    from tests.studies import stratified_tmle_properties as properties

    declared = {
        f"{family}/{cell}"
        for family, names in primary.STUDY.property_cells.items()
        for cell in names
    }
    _, _, replicate, *_ = key[0]
    out: list[Withheld] = []
    for stratum, arm in _stratified_cells(properties._draw(key)):
        for name in properties._cells_of(key):
            prop, cell = name.split("/", 1)
            label, kind = cell.split("__", 1)
            reads = label.startswith(f"v{stratum}_") and label != f"v{stratum}_ey{1 - arm}"
            if reads and kind in STRATIFIED_PACKAGE_KINDS and name in declared:
                out.append(("property", prop, cell, replicate))
    return out


def _stratified_scan() -> list[Withheld]:
    """Constant arm cells of ``canonical-stratified-tmle``, in its truth and property samples."""
    from tests.studies import canonical_stratified_tmle as primary
    from tests.studies import stratified_tmle_properties as properties

    record = primary.STUDY
    out: list[Withheld] = []
    for scenario in record.scenarios:
        for replicate in range(record.replicates):
            out += stratified_truth_withheld(scenario, replicate)
    for key in properties._payloads():
        out += stratified_property_withheld(key)
    return out


def _stratified_audit() -> Audit:
    means = tuple(f"ey[{arm}][V={stratum}]" for stratum in (0, 1, 2) for arm in (1, 0))
    cells = tuple(
        f"interval_calibration/v{stratum}_ey{arm}__correctly_specified"
        for stratum in (0, 1, 2)
        for arm in (1, 0)
    )
    return Audit(truth={"stratified_binary": means}, cells=cells, scan=_stratified_scan)


def _composite_audit() -> Audit:
    from tests.studies import composite_drtmle_properties as design

    # No scan: the smallest arm of the three-arm law holds hundreds of rows at a mean near
    # 0.69, so a constant arm cell has probability far below 1e-30 per sample.
    binary = ("ey0", "ey1")
    return Audit(
        truth={
            "binary_observational_mar": binary,
            "binary_mar_outcome_and_treatment": binary,
            design.THREE_ARM: ("ey[high]", "ey[low]", "ey[mid]"),
        }
    )


def _stratified_drtmle_foldwise_audit() -> Audit:
    # No scan: DR-TMLE inherits the constant-arm-cell trigger, but no committed sample holds a
    # constant arm-by-stratum cell. Regenerating all 4,000 samples of the primary scenario at
    # n = 2,000 and reading ``constant_outcome_cells`` per stratum found none; the smallest
    # minority-outcome count of any cell was 11 (review of the 0.2.5 release). The contraction
    # ladder's cells read the marginal ate, a difference, whose interval is unchanged.
    means = tuple(f"ey[{arm}][V={stratum}]" for stratum in (0, 1, 2) for arm in (1, 0))
    return Audit(truth={"stratified_both_correct": means})


#: Study slug to the factory of its audit declaration.
AUDITS: dict[str, Callable[[], Audit]] = {
    "canonical-stratified-tmle": _stratified_audit,
    "composite-missing-drtmle": _composite_audit,
    "stratified-drtmle-foldwise": _stratified_drtmle_foldwise_audit,
}


# ------------------------------------------------------------------ the screen

#: The screen of every registered study, one row each, beside the audits.
SCREEN_FILE = ROOT / "tests" / "canonical" / "interval-audit-screen.csv"

#: The columns of the screen, in order.
SCREEN_COLUMNS = (
    "study",
    "disposition",
    "candidate_groups",
    "moved_groups",
    "max_coverage_change",
    "flips",
    "crossings",
    "pointwise_joint_controls",
    "reason",
)

#: Studies whose committed rows are declared to carry the shipped interval already, so the screen
#: does not recompute them: a rerun replaces their rows, and recomputing the first run's rows would
#: describe a record the rerun withdraws. A study leaves when its rerun is committed, because its
#: rows then carry the shipped interval and the ordinary screen reads them with no change.
RERUN: dict[str, str] = {}

#: Why a study outside :data:`AUDITS` holds no verdict the shipped interval can move, for each
#: study whose screen row records a flip.  The screen treats every positive row group with
#: estimates and truths in ``[0, 1]`` as a bounded mean, a superset, so a flip names a group to
#: explain rather than a moved verdict.
SCREEN_REASONS: dict[str, str] = {
    "learned-rule-optimal-regret": (
        "the committed interval adds the allowance for regret to its upper end, which this screen "
        "leaves out, so it recomputes the interval without the allowance, as the no_allowance "
        "control does for covariates_20"
    ),
    "canonical-multi-arm-drtmle": (
        "root_n_and_efficiency/n_500 reads ate[medium vs high], a difference, which this screen "
        "does not model; asymmetric_audit reads it under MOVER"
    ),
    "canonical-stratified-incremental-msm": (
        "logit_v0_w is a working-model coefficient of the logit MSM, whose interval is unchanged"
    ),
    "ctmle-oat-per-arm-strata-missing": (
        "root_n_and_efficiency/n_2000 and n_4000 read the marginal ate, a difference, which this "
        "screen does not model; asymmetric_audit reads it under MOVER"
    ),
    "clustered-arm-reference": (
        "the flagged rows are arm means (ey0, ey1, bounded means) of clustered fits: every fit of "
        "the study is clustered (id=), and a clustered mean keeps the identity interval on its t "
        "reference; the range-logit scale applies to an unclustered mean only "
        "(ParameterEstimate.interval_scale)"
    ),
    "few-cluster-arm-means": (
        "the flagged rows are arm means (ey0, ey1, ey_regimen[...]) of clustered fits: every fit "
        "of the arm-mean study is clustered (id=), and a clustered mean keeps the identity "
        "interval on its t reference; the range-logit scale applies to an unclustered mean only "
        "(ParameterEstimate.interval_scale)"
    ),
    "few-cluster-arm-means-cross-fitted-ltmle": (
        "the flagged rows are arm means (ey_regimen[...], bounded means) of clustered fits: every "
        "fit of the arm-mean study is clustered (id=), and a clustered mean keeps the identity "
        "interval on its t reference; the range-logit scale applies to an unclustered mean only "
        "(ParameterEstimate.interval_scale)"
    ),
    "few-cluster-floor-cross-fitted-ltmle": (
        "the flagged rows are arm means (ey_regimen[...], bounded means) of clustered fits: every "
        "fit of the few-cluster floor study is clustered (id=), and a clustered mean keeps the "
        "identity interval on its t reference; the range-logit scale applies to an unclustered "
        "mean only (ParameterEstimate.interval_scale)"
    ),
    "few-cluster-floor-tmle": (
        "the flagged rows are arm means (ey_regimen[...], bounded means) of clustered fits: every "
        "fit of the few-cluster floor study is clustered (id=), and a clustered mean keeps the "
        "identity interval on its t reference; the range-logit scale applies to an unclustered "
        "mean only (ParameterEstimate.interval_scale)"
    ),
    "few-cluster-fold-variance": (
        "the flagged rows are the cluster_covariate cells (ey1, a bounded mean): every fit is "
        "clustered (id=), and a clustered mean keeps the identity interval on its t reference; "
        "the range-logit scale applies to an unclustered mean only "
        "(ParameterEstimate.interval_scale)"
    ),
    "option-patience": (
        "late_confounder_stop/lc3_ordered reads an exclusion share in its covered column, not an "
        "interval; the selector path withholds its interval (the study module states it)"
    ),
    "projection-thin-cells": (
        "the flagged cells are the slope of V in an identity-scale working model (msm=), whose "
        "estimates happen to lie in [0, 1]; a coefficient is not a mean, and it keeps the identity "
        "interval"
    ),
    "score-assessment": (
        "the flagged cell is a calibration slope of a CATE score, not a package interval of a mean"
    ),
    "score-assessment-compositions": (
        "the flagged cells are calibration slopes of a CATE score, not package intervals of a mean"
    ),
    "targeting-curves": (
        "the flagged cells are band and type I rows of a targeting curve with truth 0, not "
        "package intervals of a mean"
    ),
}


#: Property families whose rows hold no interval, by study, and why. Their positive rows carry a
#: finite placeholder ``std_error`` and an ``estimate`` in ``[0, 1]``, so the screen would read
#: them as bounded means; it skips them instead, and a neutral row names the reason. A family
#: whose rows publish no finite ``std_error`` needs no entry: the screen skips such rows already.
NOT_INTERVALS: dict[tuple[str, str], str] = {
    ("in-sample-design-width", "inside_limit"): (
        "inside_limit rows repeat the ATE's estimate and std_error, but covered records whether "
        "the label names no width, not an interval, so the screen skips them"
    ),
    ("in-sample-design-width", "label_supported"): (
        "label_supported rows repeat the ATE's estimate and std_error, but covered records whether "
        "the label reads supported, not an interval, so the screen skips them"
    ),
    ("in-sample-design-width", "names_width"): (
        "names_width rows repeat the ATE's estimate and std_error, but covered records whether "
        "the label names the width, not an interval, so the screen skips them"
    ),
    **{
        ("in-sample-design-width-longitudinal", family): (
            f"{family} rows repeat the effect's estimate and std_error, but covered records an "
            "event of the label, not an interval, so the screen skips them"
        )
        for family in ("inside_limit", "label_supported", "names_width", "early_horizon")
    },
    ("survival-calibration-continuous", "censored_pit"): (
        "censored_pit rows hold a p-value in estimate and a placeholder std_error of 1; covered "
        "and rejected record the test's rejection, not an interval, so the screen skips them"
    ),
    ("survival-calibration-local", "censored_pit_local"): (
        "censored_pit_local rows hold a p-value in estimate and a placeholder std_error of 1; "
        "covered and rejected record the test's rejection, not an interval, so the screen skips "
        "them"
    ),
    ("longitudinal-calibration", "path_calibration"): (
        "path_calibration rows hold a p-value in estimate and a placeholder std_error of 1; "
        "covered and rejected record the test's rejection, not an interval, so the screen skips "
        "them"
    ),
    ("calibration-columns", "calibration_columns"): (
        "calibration_columns rows hold a p-value in estimate and a placeholder std_error of 1; "
        "covered and rejected record the test's rejection, not an interval, so the screen skips "
        "them"
    ),
    ("inverse-weight-calibration", "inverse_weight"): (
        "inverse_weight rows hold a test's finding flag in estimate and a placeholder "
        "std_error of 1; covered and rejected record the test's rejection, not an interval, so "
        "the screen skips them"
    ),
    ("inverse-weight-calibration", "balance"): (
        "balance rows hold a finding flag (B1: W1's weighted SMD and its null-form SE, read by "
        "a bootstrap of their SE ratio, not by covered); covered and rejected record the test's "
        "rejection, not an interval, so the screen skips them"
    ),
    ("inverse-weight-calibration-longitudinal", "inverse_weight"): (
        "inverse_weight rows hold a test's finding flag in estimate and a placeholder "
        "std_error of 1; covered and rejected record the test's rejection, not an interval, so "
        "the screen skips them"
    ),
    ("inverse-weight-calibration-longitudinal", "balance"): (
        "balance rows hold a finding flag over time in estimate and a placeholder std_error of "
        "1; covered and rejected record the test's rejection, not an interval, so the screen "
        "skips them"
    ),
    ("inverse-weight-calibration-families", "inverse_weight"): (
        "inverse_weight rows hold a test's finding flag in estimate and a placeholder "
        "std_error of 1; covered and rejected record the test's rejection, not an interval, so "
        "the screen skips them"
    ),
    ("inverse-weight-calibration-families", "balance"): (
        "balance rows hold a confounding finding flag in estimate and a placeholder std_error "
        "of 1; covered and rejected record the test's rejection, not an interval, so the screen "
        "skips them"
    ),
}


def bounded_heads() -> frozenset[str]:
    """The parameter heads of a bounded level: the package's mean targets and longitudinal levels.

    The point-treatment heads are the built-in targets declared ``bounded="mean"``; the
    longitudinal heads are every name ``_level_head`` gives.  A truth row whose estimand starts
    with one of them is a screen candidate.
    """
    from itertools import product

    from cleverly.longitudinal.estimator import _level_head
    from cleverly.targets.builtin import BUILTIN_TARGETS

    heads = {target.name for target in BUILTIN_TARGETS if target.bounded == "mean"}
    for survival, competing, complement in product((False, True), repeat=3):
        try:
            heads.add(_level_head(survival=survival, competing=competing, complement=complement))
        except Exception:  # a combination with no level, such as a complement of a mean
            continue
    return frozenset(heads)


def _exact_interval(count: int, total: int, level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0
    low = 0.0 if count == 0 else float(beta_quantile(tail, count, total - count + 1))
    high = 1.0 if count == total else float(beta_quantile(1.0 - tail, count + 1, total - count))
    return low, high


def _screen_groups(
    record: StudyRecord, heads: frozenset[str], property_rows: pd.DataFrame | None = None
) -> Iterator[tuple[str, Any, str]]:
    """Each candidate group of the study: its key, its rows and ``"truth"`` or ``"property"``.

    ``property_rows`` are the committed property rows when the caller has read them already. A
    property group keeps their index, so a caller can write a recomputed column back.
    """
    path = record.artifacts / "replicates.parquet"
    if row_file_exists(path):
        rows = read_rows(path)
        rows = rows.loc[rows["implementation"] == record.implementation]
        for (scenario, estimand), group in rows.groupby(["scenario", "estimand"], sort=True):
            if str(estimand).split("[", 1)[0] in heads:
                yield f"{scenario}/{estimand}", group, "truth"
    path = record.artifacts / "property-replicates.parquet"
    if property_rows is None and row_file_exists(path):
        property_rows = read_rows(path)
    if property_rows is not None:
        rows = property_rows.loc[property_rows["role"] == "positive"]
        # Positions, not the groupby's iteration, which copies every row before the first group.
        grouped = rows.groupby(["property", "cell"], sort=True).indices
        for (prop, cell), positions in grouped.items():
            yield f"{prop}/{cell}", rows.iloc[positions], "property"


def _crosses(before: tuple[float, float], after: tuple[float, float], margins: Any) -> bool:
    """Whether a moved exact coverage interval crosses a threshold a coverage verdict reads.

    The thresholds are the lower end against the coverage floor, the lower end against the
    calibration band's lower end, and the interval inside the calibration band. A cell whose
    rule reads only another threshold, such as a share floor of a cell whose ``covered`` holds
    an event, is not re-judged. With this filter replaced by ``True`` on 2026-11-13, the own
    verdicts of every registered study moved only where the screen flips, and at the two
    share cells of ``isotonic-binding`` (``binding_witness`` and ``material_move``), whose
    ``covered`` is an event with a placeholder standard error, not an interval.
    """
    floor, band = margins.coverage_floor, margins.calibration_coverage

    def sides(interval: tuple[float, float]) -> tuple[bool, bool, bool]:
        low, high = interval
        return low >= floor, low >= band[0], band[0] <= low and high <= band[1]

    return sides(before) != sides(after)


def _moved_verdicts(
    record: StudyRecord,
    committed: pd.DataFrame,
    recomputed: pd.DataFrame,
    families: Iterable[str],
) -> list[str]:
    """The ``property/cell`` keys of ``families`` whose own verdict changes with ``covered``.

    The study's ``summarize_properties`` judges each cell against what its own rule reads: the
    coverage floor, the calibration band or its lower end, a floor the study declares, or a
    comparison with another cell. It runs on the committed rows and on the rows with the
    normal-logit interval's ``covered``, and a cell whose ``passed`` differs is a flip. It reads the
    rows of ``families`` alone, or every row when a family's rule needs another family.
    """
    summarize = record.properties().summarize_properties
    columns = ["property", "cell", "passed"]
    within = committed["property"].isin(list(families)).to_numpy()
    whole = bool(within.all())
    try:
        before = summarize(_handed(committed if whole else committed.loc[within]))
        after = summarize(_handed(recomputed if whole else recomputed.loc[within]))
    except Exception:  # a family whose rule reads another family's rows
        before, after = summarize(_handed(committed)), summarize(_handed(recomputed))
    before = before.loc[:, columns].set_index(["property", "cell"])
    after = after.loc[:, columns].set_index(["property", "cell"])
    joined = before.join(after, how="outer", lsuffix="_before", rsuffix="_after")
    changed = joined["passed_before"].astype(str) != joined["passed_after"].astype(str)
    return [f"{prop}/{cell}" for prop, cell in joined.index[changed]]


#: The suffix of a stopping-rule study's cell whose ``covered`` column reads the residual, not an
#: interval (``tests/studies/_option_stopping_cells.py``).
WITNESS_SUFFIX = "__witness"
#: The suffix of a stopping-rule study's cell that reads the widened interval.
WIDENED_SUFFIX = "__widened"


#: Whether pandas copies on write, so that a shallow copy is one no write can reach through.
_COPY_ON_WRITE = int(pd.__version__.split(".", 1)[0]) >= 3


def _handed(frame: pd.DataFrame) -> pd.DataFrame:
    """A frame a summary may write to without reaching ``frame``.

    Under copy-on-write that is a shallow copy, and a study of millions of rows is not held
    twice more; before pandas 3 it is a deep one.
    """
    return frame.copy(deep=not _COPY_ON_WRITE)


def _groups_holding(record: StudyRecord, keys: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """``keys`` with every member of each declared group (``PROPERTY_GROUPS``) that holds one."""
    out = set(keys)
    for family, declared in getattr(record.properties(), "PROPERTY_GROUPS", {}).items():
        for members in declared:
            group = {(str(family), str(cell)) for cell in members}
            if group & keys:
                out |= group
    return out


def _stopping_rule_study(record: StudyRecord) -> bool:
    """Whether the study's property rows carry the residual of a declared stopping rule."""
    path = record.artifacts / "property-replicates.parquet"
    return row_file_exists(path) and "residual" in row_schema(path).names


def _screen_margin(key: str, group: Any, alpha: float, *, stopping_rule: bool) -> Any:
    """Extra half-width beyond the normal reference, in level units.

    Widened property rows record the residual in standard errors. Truth rows record only
    the endpoints. For the point study's binary mean, recover the width on the logit scale
    before converting to level units. It includes both the t quantile increment and the
    stopping margin. Other truth candidates use the average of the two level half-widths,
    which recovers the stopping margin for an identity-normal interval. Ignore roundoff
    below ``1e-9 * se``. Studies without a stopping rule use no margin in this screen.
    """
    se = group["std_error"].to_numpy(dtype=float)
    if not stopping_rule:
        return np.zeros_like(se)
    if "residual" in group.columns:
        if not key.endswith(WIDENED_SUFFIX):
            return np.zeros_like(se)
        return np.abs(group["residual"].to_numpy(dtype=float)) * se
    if {"ci_lower", "ci_upper", "inference_scale"} <= set(group.columns) and (
        group["inference_scale"] == "identity"
    ).all():
        lower = group["ci_lower"].to_numpy(dtype=float)
        upper = group["ci_upper"].to_numpy(dtype=float)
        half = (upper - lower) / 2
        if ((lower > 0) & (upper < 1)).all():
            # inference_scale names the estimate's reporting scale, not the interval map.
            p = group["estimate"].to_numpy(dtype=float)
            if np.allclose((logit(lower) + logit(upper)) / 2, logit(p), atol=1e-12, rtol=0):
                half = (logit(upper) - logit(lower)) / 2 * p * (1 - p)
        extra = half - stats.norm.ppf(1.0 - alpha / 2.0) * se
        return np.where(extra > 1e-9 * se, extra, 0.0)
    return np.zeros_like(se)


def _pointwise_joint_controls(record: StudyRecord) -> int:
    path = record.artifacts / "property-replicates.parquet"
    if not row_file_exists(path):
        return 0
    # The names alone, as categories: a study of tens of millions of rows has a few thousand.
    column = read_row_columns(path, ["cell"])["cell"]
    names = (
        column.cat.categories
        if isinstance(column.dtype, pd.CategoricalDtype)
        else column.dropna().drop_duplicates()
    )
    cells = pd.Series(names, dtype=object).astype(str)
    return int(cells.str.endswith("__pointwise_joint_control").sum())


#: The property columns the screen reads: a group's keys, its interval and its margin.
SCREEN_READS = frozenset(
    {
        "property",
        "cell",
        "role",
        "estimate",
        "truth",
        "std_error",
        "covered",
        "residual",
        "inference_scale",
        "ci_lower",
        "ci_upper",
        "shown",
    }
)


def _has_interval(key: str, group: pd.DataFrame, eligible: np.ndarray) -> np.ndarray:
    """The eligible draws that show an interval.

    Only a withheld interval may lack its ``covered``: a draw is withheld when its row says
    ``shown`` is False. Any other missing value is a broken row, and stops the screen.
    """
    present = np.isfinite(group["covered"].to_numpy(dtype=float))
    withheld = (
        (group["shown"] == False).to_numpy(dtype=bool)  # noqa: E712
        if "shown" in group
        else np.zeros(len(group), dtype=bool)
    )
    broken = int((eligible & ~present & ~withheld).sum())
    if broken:
        raise ValueError(
            f"{key}: {broken} draws lack ``covered`` and no row says they are withheld"
        )
    return eligible & present


def screen_row(
    record: StudyRecord,
    heads: frozenset[str] | None = None,
    cells: frozenset[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """One study's screen row, recomputed from its committed rows.

    A candidate is a package truth-row group whose estimand head is a bounded level
    (:func:`bounded_heads`), or a positive property cell, whose estimates and truths all lie in
    ``[0, 1]``.  The screen reads each candidate under the normal-logit interval with the
    committed estimate and standard error, as :func:`shipped` does, and counts the candidates
    whose coverage moves.  Each flip is judged against what its own verdict reads. A truth-row
    group flips when its exact coverage interval, at the study's confidence level, changes side
    of the coverage floor, which is all its verdict reads (``performance.py``). A property cell
    is a crossing when its exact interval crosses the coverage floor or the calibration band's
    lower end, or enters or leaves the band (:func:`_crosses`). The families with a crossing are
    then judged by the study's own ``summarize_properties`` with every moved group carrying the
    normal-logit ``covered``, and each cell whose ``passed`` changes is a flip
    (:func:`_moved_verdicts`). A crossing that is not a flip is a cell whose verdict does not
    move. Every audited flip is audited, and every other flip needs a reason in
    :data:`SCREEN_REASONS`.

    With ``cells``, the fast tier's verified cells of a budgeted study
    (:mod:`~tests.studies.evidence.verification`), only those property cells are screened, and
    the verdicts are recomputed on the groups that hold a moved cell: the budget rests on each
    verdict reading its own group alone.  The counts then describe the subset, not the study.

    A moments record (``record_kind="moments"``) commits no per-draw property rows, so only its
    truth rows are screened.
    """
    slug = record.slug
    if slug in RERUN:
        return {
            "study": slug,
            "disposition": "rerun",
            "candidate_groups": 0,
            "moved_groups": 0,
            "max_coverage_change": 0.0,
            "flips": "",
            "crossings": "",
            "pointwise_joint_controls": _pointwise_joint_controls(record),
            "reason": RERUN[slug],
        }
    heads = bounded_heads() if heads is None else heads
    margins = record.margins
    candidates = moved = 0
    largest = 0.0
    flips: list[str] = []
    stopping_rule = _stopping_rule_study(record)
    path = record.artifacts / "property-replicates.parquet"
    # The screen reads a few columns; the whole rows are read only for a moved verdict.
    if cells is not None:
        committed_rows = read_cells(
            path, cells, [name for name in row_schema(path).names if name in SCREEN_READS]
        )
    elif row_file_exists(path):
        committed_rows = read_row_columns(
            path, [name for name in row_schema(path).names if name in SCREEN_READS]
        )
    else:
        committed_rows = None
    recomputed: list[tuple[Any, np.ndarray]] = []
    crossings: list[str] = []
    families: set[str] = set()
    moved_cells: set[tuple[str, str]] = set()
    for key, group, kind in _screen_groups(record, heads, committed_rows):
        if stopping_rule and key.endswith(WITNESS_SUFFIX):
            continue
        if kind == "property" and (slug, key.split("/", 1)[0]) in NOT_INTERVALS:
            continue
        estimate = group["estimate"].to_numpy(dtype=float)
        truth = group["truth"].to_numpy(dtype=float)
        se = group["std_error"].to_numpy(dtype=float)
        finite = np.isfinite(estimate) & np.isfinite(truth) & np.isfinite(se)
        finite = _has_interval(f"{slug} {key}", group, finite)
        if not finite.any():
            continue
        margin = _screen_margin(key, group, margins.alpha, stopping_rule=stopping_rule)[finite]
        estimate, truth, se = estimate[finite], truth[finite], se[finite]
        committed = group["covered"].to_numpy()[finite].astype(int)
        unit = (estimate >= 0.0) & (estimate <= 1.0) & (truth >= 0.0) & (truth <= 1.0)
        if not (unit & (se > 0.0)).all():
            continue
        candidates += 1
        inside = (estimate > 0.0) & (estimate < 1.0)
        # An estimate next to 0 makes the logit half-width overflow to an infinite interval,
        # which covers; the guard keeps that a reading rather than a warning.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            low, high = logit_interval(
                np.where(inside, estimate, 0.5), se, alpha=margins.alpha, margin=margin
            )
        covered = (inside & (low <= truth) & (truth <= high)).astype(int)
        if (covered == committed).all():
            continue
        moved += 1
        total = len(covered)
        largest = max(largest, abs(float(covered.mean()) - float(committed.mean())))
        before = _exact_interval(int(committed.sum()), total, margins.confidence_level)
        after = _exact_interval(int(covered.sum()), total, margins.confidence_level)
        if kind == "truth":
            # A truth row's verdict reads the coverage floor alone (performance.py).
            floor = margins.coverage_floor
            if (before[0] >= floor) != (after[0] >= floor):
                flips.append(key)
        else:
            recomputed.append((group.index[finite], covered))
            moved_cells.add((str(group["property"].iloc[0]), str(group["cell"].iloc[0])))
            if _crosses(before, after, margins):
                crossings.append(key)
                families.add(str(group["property"].iloc[0]))
    if families:
        if cells is None:
            committed_rows = read_rows(path)
        else:
            # Each verdict reads its own group, so the groups that hold a moved cell decide. Their
            # rows alone are read whole, and keep the labels the groups above were read under.
            held = cells & _groups_holding(record, moved_cells)
            keys = pd.MultiIndex.from_frame(committed_rows[["property", "cell"]])
            labels = committed_rows.index[keys.isin(sorted(held))]
            del committed_rows, keys
            committed_rows = read_cells(path, held).set_axis(labels)
        shipped = committed_rows["covered"].to_numpy(copy=True)
        for index, covered in recomputed:
            shipped[committed_rows.index.get_indexer(index)] = covered
        property_rows = _handed(committed_rows).assign(covered=shipped)
        flips.extend(_moved_verdicts(record, committed_rows, property_rows, sorted(families)))
    if slug in AUDITS:
        disposition, reason = "audited", AUDIT_FILE
    elif flips:
        disposition, reason = "declared", SCREEN_REASONS.get(slug, "")
    else:
        skipped = [why for (study, _), why in sorted(NOT_INTERVALS.items()) if study == slug]
        disposition, reason = "neutral", "; ".join(skipped)
    return {
        "study": slug,
        "disposition": disposition,
        "candidate_groups": candidates,
        "moved_groups": moved,
        "max_coverage_change": round(largest, 6),
        "flips": ";".join(flips),
        "crossings": ";".join(crossings),
        "pointwise_joint_controls": _pointwise_joint_controls(record),
        "reason": reason,
    }


def write_screen(slugs: set[str] | None = None) -> Path:
    """Recompute the screen of every registered study and write it; its path."""
    heads = bounded_heads()
    kept = read_screen().set_index("study", drop=False) if slugs is not None else None
    frame = pd.DataFrame(
        [
            screen_row(record, heads)
            if kept is None
            or (slugs is not None and record.slug in slugs)
            or record.slug not in kept.index
            else kept.loc[record.slug].to_dict()
            for record in sorted(registered(), key=lambda r: r.slug)
        ],
        columns=list(SCREEN_COLUMNS),
    )
    frame.to_csv(SCREEN_FILE, index=False, lineterminator="\n")
    return SCREEN_FILE


def read_screen() -> pd.DataFrame:
    """The committed screen, with empty text cells as ``""``."""
    frame = pd.read_csv(SCREEN_FILE, keep_default_na=False)
    return frame


def record_for(slug: str) -> StudyRecord:
    """The registered study of ``slug``."""
    for record in registered():
        if record.slug == slug:
            return record
    raise KeyError(slug)


def write(slug: str) -> Path:
    """Build and write one study's audit file; its path."""
    record = record_for(slug)
    frame = build(record, AUDITS[slug]()).drop(columns=list(VALUES))
    path = record.artifacts / AUDIT_FILE
    write_rows(frame, path, dtype=dict.fromkeys(TEXT, str))
    return path


def main(argv: list[str] | None = None) -> None:
    """Write the audit file of each named study."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("studies", nargs="*", choices=sorted(AUDITS))
    parser.add_argument("--screen", action="store_true", help="rewrite the screen of every study")
    arguments = parser.parse_args(argv)
    for slug in arguments.studies:
        print(write(slug))
    if arguments.screen:
        print(write_screen())


if __name__ == "__main__":
    main()
