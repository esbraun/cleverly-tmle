"""The per-replication artefact contract, and the integrity checks every study gets.

The replication file is the only primary artefact: every summary, verdict and quoted number
is recomputed from it.  That makes its integrity the one thing nothing downstream can catch,
so it is checked here rather than in any single study.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from tests.studies.evidence.registry import StudyRecord

REPLICATE_COLUMNS = (
    "implementation",
    "scenario",
    "replicate",
    "n",
    "estimand",
    "truth",
    "estimate",
    "inference_estimate",
    "std_error",
    "ci_lower",
    "ci_upper",
    "inference_scale",
    "covered",
    "initial_estimate",
)

#: The scales an implementation may report its standard error on.  ``paf`` is why there are
#: three: ``tmle3`` reports it as a log-risk-ratio quantity mapped through ``1 - exp(-x)``.
#:
#: ``inference_scale`` names the scale of ``std_error`` and ``inference_estimate``, which for a
#: ``cleverly`` estimate is the scale of ``ParameterEstimate.inference_value``: the transform's for
#: a transformed estimate, ``"log"`` for a ratio, ``"identity"`` otherwise.  It is not
#: ``ParameterEstimate.interval_scale``, the rule the interval is formed by.  A range-logit,
#: MOVER or skew-t interval keeps ``"identity"``, because
#: its standard error and estimate stay on the level scale, and ``ci_lower``, ``ci_upper`` and
#: ``covered`` record that interval as the estimator gives it.
INFERENCE_SCALES = frozenset({"identity", "log", "negative_log_complement"})

#: A per-cell coverage below this is not a low-coverage finding, it is a broken join.
PLAUSIBLE_COVERAGE = 0.5

#: Relative slack on truth constancy, for the round trip through the reference container.
TRUTH_TOLERANCE = 1e-9


def reported_inference(estimate: Any) -> tuple[float, float, float]:
    """``(std_error, low, high)`` for a replicate row, under any inference status.

    Read through ``plugin_std_error`` and ``plugin_interval`` with no branch.  Those two
    accessors call the private bodies ``std_error`` and ``ci`` call, so an estimate whose
    inference the package supplies gives the numbers it always gave, bit for bit, and a
    selector-path collaborative estimate gives its retained working-mechanism
    diagnostic, which is the same arithmetic on the same curve.  The row records which
    of the two it measured only through the study that wrote it: the evidence pages say
    so for the two selector rows.

    One reader for every study is what keeps one rule here.
    ``multi_arm_common.rows_from_result`` and ``point_study_helpers.primary_rows`` are
    shared with studies that keep inferential estimates, and they read through this.

    The row schema does not move.  ``REPLICATE_COLUMNS`` is the shared contract of every
    registered study, and ``std_error``/``ci_lower``/``ci_upper``/``covered`` stay: the
    evidence pages say what those columns measure for the two selector rows.

    Parameters
    ----------
    estimate : Any
        A :class:`~cleverly.inference.ParameterEstimate` from a fitted result.

    Returns
    -------
    tuple of float
        The standard error and the interval endpoints the row records.
    """
    low, high = estimate.plugin_interval
    return float(estimate.plugin_std_error), float(low), float(high)


def reported_pvalue(estimate: Any) -> float:
    """The two-sided Wald p-value for a replicate row, under any inference status.

    The companion of :func:`reported_inference` for the ``rejected`` column. It reads
    ``estimate._plugin_pvalue()``, which is the body ``pvalue`` calls, so an estimate whose
    inference the package supplies gives the number it always gave, bit for bit. A
    non-inferential estimate gives the same arithmetic on its retained diagnostic, and the
    evidence page of any study that measures one says so.

    Parameters
    ----------
    estimate : Any
        A :class:`~cleverly.inference.ParameterEstimate` from a fitted result.

    Returns
    -------
    float
        The p-value the row compares with its level.
    """
    return float(estimate._plugin_pvalue())


def truth_on_inference_scale(estimand: str, truth: float, scale: str) -> float:
    """Map truth to the scale an implementation reports its standard error on."""
    if scale == "identity":
        return truth
    if scale == "log":
        return math.log(truth)
    if scale == "negative_log_complement":
        return -math.log1p(-truth)
    raise ValueError(f"unknown inference scale {scale!r} for {estimand}")


def validate_replicates(
    rows: pd.DataFrame, *, record: StudyRecord, failures: pd.DataFrame | None = None
) -> None:
    """Refuse a replication file that cannot be what it claims to be.

    ``failures`` are the comparator's recorded failures (``failures.csv``, RM39 part a2).  A
    cell may then hold fewer rows than declared, but only when its missing replicates are
    exactly the recorded ones; :func:`tests.studies.evidence.failures.reconcile` checks that.

    The failure this exists for is a mis-joined truth column: every downstream summary stays
    arithmetically self-consistent while measuring the wrong thing, and a coverage column
    that came out all-zero or all-one reads as a catastrophic estimator rather than as a bad
    merge.  Truth constancy and the coverage-from-endpoints identity catch it directly, which
    a range check on the coverage column alone does not.
    """
    if tuple(rows.columns) != REPLICATE_COLUMNS:
        raise ValueError(
            f"{record.slug}: replication columns are {tuple(rows.columns)}, "
            f"expected {REPLICATE_COLUMNS}"
        )
    unknown = set(rows["inference_scale"]) - INFERENCE_SCALES
    if unknown:
        raise ValueError(f"{record.slug}: unknown inference scales {sorted(unknown)}")
    if set(rows["implementation"]) != set(record.implementations):
        raise ValueError(
            f"{record.slug}: implementations {sorted(set(rows['implementation']))} "
            f"do not match the declared {record.implementations}"
        )
    if set(rows["scenario"]) != set(record.scenarios):
        raise ValueError(
            f"{record.slug}: scenarios {sorted(set(rows['scenario']))} do not match "
            f"the declared {sorted(record.scenarios)}"
        )
    if not np.isin(rows["covered"], (0, 1)).all():
        raise ValueError(f"{record.slug}: the coverage column is not an indicator")
    # An interval that cleverly withholds has no limits. The recomputation below makes it a miss.
    withheld = rows[["ci_lower", "ci_upper"]].isna().all(axis=1)
    withheld &= rows["implementation"] == record.implementation
    missing_se = (
        withheld
        & (record.slug == "missingness-tilt-inference")
        & rows["estimand"].str.startswith(("par[", "paf["))
        & rows["std_error"].isna()
    )
    errors = rows.loc[~missing_se, "std_error"]
    if (
        not np.isfinite(rows[["estimate", "inference_estimate"]].to_numpy()).all()
        or not np.isfinite(errors).all()
    ):
        raise ValueError(f"{record.slug}: non-finite estimates or standard errors")
    if not (errors > 0.0).all():
        raise ValueError(f"{record.slug}: non-positive standard errors")
    if not (withheld | (rows["ci_lower"] <= rows["ci_upper"])).all():
        raise ValueError(f"{record.slug}: inverted confidence intervals")

    varies = record.truth_varies_by_replicate
    if varies and set(rows["inference_scale"]) != {"identity"}:
        # The error is read on the scale of the estimate.  A per-row truth on another scale
        # would need its own map for every row, and no study declares one.
        raise ValueError(
            f"{record.slug}: a truth that varies by replication is read on the level scale "
            f"only; found {sorted(set(rows['inference_scale']))}"
        )
    if varies and not np.isfinite(rows["truth"].to_numpy(dtype=float)).all():
        raise ValueError(f"{record.slug}: non-finite truths")

    # Row by row, so a record whose truth varies checks each row against its own truth.
    recomputed = ((rows["ci_lower"] <= rows["truth"]) & (rows["truth"] <= rows["ci_upper"])).astype(
        int
    )
    disagreeing = int((recomputed != rows["covered"]).sum())
    if disagreeing:
        raise ValueError(
            f"{record.slug}: {disagreeing} rows whose coverage indicator disagrees with "
            f"their own interval and truth"
        )

    for (scenario, estimand), group in rows.groupby(["scenario", "estimand"], sort=True):
        if estimand not in record.scenarios[str(scenario)]:
            raise ValueError(f"{record.slug}: {scenario} reports undeclared estimand {estimand}")
        if varies:
            continue
        spread = float(group["truth"].max() - group["truth"].min())
        # Not exact equality: the truth travels to the reference implementation through a
        # CSV and back, so the two sides can differ in the last bit or two.  A mis-joined
        # truth differs by orders of magnitude, not by an ulp.
        if spread > TRUTH_TOLERANCE * max(1.0, abs(float(group["truth"].iloc[0]))):
            raise ValueError(
                f"{record.slug}: truth for {scenario}/{estimand} varies by {spread:g} across "
                f"rows; the truth column is joined wrong"
            )
    for scenario, estimands in record.scenarios.items():
        subset = rows.loc[rows["scenario"] == scenario]
        if set(subset["estimand"]) != set(estimands):
            raise ValueError(
                f"{record.slug}: {scenario} has estimands {sorted(set(subset['estimand']))}, "
                f"declared {sorted(estimands)}"
            )
    if record.reference_scenarios:
        # A reference that reaches part of the study must report exactly its declared cells,
        # and the subject every cell, so a lost cell is refused rather than left unpaired.
        for implementation in record.implementations:
            own = rows.loc[rows["implementation"] == implementation]
            present = set(
                zip(own["scenario"].astype(str), own["estimand"].astype(str), strict=True)
            )
            declared = {
                (scenario, name)
                for scenario, names in record.reported(implementation).items()
                for name in names
            }
            if present != declared:
                raise ValueError(
                    f"{record.slug}: {implementation} reports the cells "
                    f"{sorted(present - declared)} beyond and lacks {sorted(declared - present)} "
                    "of its declared cells"
                )
    counts = rows.groupby(["implementation", "scenario", "estimand"], sort=True).size()
    # A reference that fits a declared prefix reports that many replicates of its scenario.
    declared_counts = pd.Series(
        [record.replicates_of(str(key[0]), str(key[1])) for key in counts.index],
        index=counts.index,
    )
    wrong = counts[counts != declared_counts]
    if failures is not None and not failures.empty:
        from tests.studies.evidence.failures import reconcile

        reconcile(rows, failures, record=record)
    elif not wrong.empty:
        raise ValueError(
            f"{record.slug}: cells with a replication count other than the declared "
            f"{record.replicates} (or the reference's declared prefix):\n"
            f"{wrong.to_string()}"
        )
    expected_n = rows["scenario"].map(record.sizes(record.n))
    if not (rows["n"] == expected_n).all():
        sizes = record.sizes(record.n)
        declared = record.n if len(set(sizes.values())) <= 1 else sizes
        raise ValueError(f"{record.slug}: rows with a sample size other than {declared}")
    coverage = rows.groupby(["implementation", "scenario", "estimand"], sort=True)["covered"].mean()
    implausible = coverage[coverage < PLAUSIBLE_COVERAGE]
    if not implausible.empty:
        raise ValueError(
            f"{record.slug}: cells whose coverage is below {PLAUSIBLE_COVERAGE:.0%}, which is a "
            f"broken join rather than a low-coverage finding:\n{implausible.to_string()}"
        )
