"""Descriptive summaries, and each implementation's own verdict against known truth.

These verdicts are what stops agreement between two poor implementations from counting as
evidence: each is measured against the law, not against the other.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cleverly.utils.parallel import map_parallel
from cleverly.validation import ReplicationRecord, summarize_replications
from tests.parallel import STUDY_JOBS
from tests.studies.evidence.inference import (
    Interval,
    bootstrap,
    clopper_pearson,
    percentile_interval,
    standardized_bias_verdict,
)
from tests.studies.evidence.properties import error_summary
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.schema import truth_on_inference_scale
from tests.studies.evidence.seeds import stream_seed

CELL_KEYS = ["implementation", "scenario", "estimand"]


def with_counts(
    rows: pd.DataFrame, summary: pd.DataFrame, keys: list[str] = CELL_KEYS
) -> pd.DataFrame:
    """The primary schema encodes withholding as two missing limits.

    Keep the published schema for files with no absent intervals.
    """
    if {"ci_lower", "ci_upper"} <= set(rows):
        # Other designs (e.g. missingness tilt) publish their own missing-interval
        # accounting. Do not add a column to their historical summary schemas.
        subject = (
            rows["implementation"].str.startswith("cleverly-learned-rule-")
            | (rows["implementation"] == "cleverly-learned-regimen-ltmle")
            | (
                (rows["implementation"] == "cleverly")
                & (rows["scenario"] == "censored_repeated_outcome")
            )
        )
        held = subject & rows["ci_lower"].isna() & rows["ci_upper"].isna()
        if held.any():
            if not rows.loc[held, "covered"].eq(0).all():
                raise ValueError("a withheld primary interval cannot cover")
            counts = held.groupby([rows[key] for key in keys]).sum()
            summary = summary.join(counts.rename("withheld_replicates"), on=keys)
    return summary


def summarize(rows: pd.DataFrame, *, truth_varies: bool = False) -> pd.DataFrame:
    """Recompute the published performance table from the per-replication rows.

    ``truth_varies`` is :attr:`StudyRecord.truth_varies_by_replicate`.  Given it, every
    statistic reads the error ``estimate - truth`` of each row, ``truth`` publishes the mean
    truth, and ``truth_min`` and ``truth_max`` follow it.
    """
    if truth_varies:
        return _summarize_errors(rows)
    records: list[dict[str, Any]] = []
    for key, group in rows.groupby(CELL_KEYS, sort=True):
        implementation, scenario, estimand = key
        inference = group["inference_estimate"].to_numpy(dtype=float)
        truth = float(group["truth"].iloc[0])
        truth_inference = truth_on_inference_scale(
            str(estimand), truth, str(group["inference_scale"].iloc[0])
        )
        replicates = len(group)
        summary = summarize_replications(
            tuple(
                ReplicationRecord(
                    replicate=index,
                    seed=-1,
                    estimand=str(estimand),
                    truth=float(row.truth),
                    estimate=float(row.estimate),
                    std_error=float(row.std_error),
                    # Most artifact rows keep the limits as ci_lower and ci_upper; a row
                    # without them has none to give, and summarize_replications reads only
                    # the verdict.
                    lower=float(getattr(row, "ci_lower", float("nan"))),
                    upper=float(getattr(row, "ci_upper", float("nan"))),
                    covered=bool(row.covered),
                    rejected=False,
                    inference_estimate=float(row.inference_estimate),
                    alpha=0.05,
                )
                for index, row in enumerate(group.itertuples(index=False))
            ),
            estimand=str(estimand),
            n=int(group["n"].iloc[0]),
        )
        mean_se, ratio = summary.mean_std_error, summary.se_ratio
        extra = {}
        if implementation == "cleverly-missingness-tilt":
            shown = group["std_error"].notna().to_numpy()
            if rows["std_error"].isna().any():
                extra["withheld_share"] = 1 - shown.mean()
            if not shown.all():
                mean_se = float(group["std_error"].mean())
                sd = np.std(inference[shown], ddof=1) if shown.sum() > 1 else np.nan
                ratio = mean_se / sd if sd > 0 else np.nan
        empirical_se = float(np.std(inference, ddof=1))
        inference_bias = float(np.mean(inference) - truth_inference)
        records.append(
            {
                "implementation": implementation,
                "scenario": scenario,
                "estimand": estimand,
                "n": int(group["n"].iloc[0]),
                "replicates": replicates,
                "truth": truth,
                "mean_estimate": summary.mean_estimate,
                "bias": summary.bias,
                "bias_se": summary.bias_se,
                "root_n_bias": summary.root_n_bias,
                "rmse": summary.rmse,
                "empirical_se": empirical_se,
                "mean_std_error": mean_se,
                "se_ratio": ratio,
                "coverage": summary.coverage,
                "coverage_se": summary.coverage_se,
                "inference_bias": inference_bias,
                "standardized_bias": inference_bias / empirical_se,
                **extra,
            }
        )
    return with_counts(rows, pd.DataFrame.from_records(records))


def _summarize_errors(rows: pd.DataFrame) -> pd.DataFrame:
    """The performance table of a record whose truth varies by replication.

    The schema has already refused any scale but the identity, so the inference estimate is
    the estimate and each row's error is on the scale its interval was reported on.
    """
    records: list[dict[str, Any]] = []
    for key, group in rows.groupby(CELL_KEYS, sort=True):
        implementation, scenario, estimand = key
        truths = group["truth"].to_numpy(dtype=float)
        errors = group["estimate"].to_numpy(dtype=float) - truths
        inference_errors = group["inference_estimate"].to_numpy(dtype=float) - truths
        summary = error_summary(
            errors,
            group["std_error"].to_numpy(dtype=float),
            group["covered"].to_numpy(),
            np.zeros(len(group), dtype=bool),
            n=int(group["n"].iloc[0]),
            alpha=0.05,
        )
        empirical_se = float(np.std(inference_errors, ddof=1))
        inference_bias = float(np.mean(inference_errors))
        records.append(
            {
                "implementation": implementation,
                "scenario": scenario,
                "estimand": estimand,
                "n": int(group["n"].iloc[0]),
                "replicates": len(group),
                "truth": float(np.mean(truths)),
                "truth_min": float(np.min(truths)),
                "truth_max": float(np.max(truths)),
                "mean_estimate": float(group["estimate"].mean()),
                "bias": summary.bias,
                "bias_se": summary.bias_se,
                "root_n_bias": summary.root_n_bias,
                "rmse": summary.rmse,
                "empirical_se": empirical_se,
                "mean_std_error": summary.mean_std_error,
                "se_ratio": summary.se_ratio,
                "coverage": summary.coverage,
                "coverage_se": summary.coverage_se,
                "inference_bias": inference_bias,
                "standardized_bias": inference_bias / empirical_se,
            }
        )
    return with_counts(rows, pd.DataFrame.from_records(records))


def se_ratio_interval(
    inference: np.ndarray,
    std_errors: np.ndarray,
    *,
    record: StudyRecord,
    seed: int,
) -> Interval:
    """Bootstrap interval for mean reported SE over empirical SD."""
    samples = bootstrap(
        {"inference": inference, "std_error": std_errors},
        {
            "ratio": lambda draw: (
                draw["std_error"].mean(axis=1) / draw["inference"].std(axis=1, ddof=1)
            )
        },
        replicates=record.margins.bootstrap_replicates,
        seed=seed,
    )["ratio"]
    return percentile_interval(samples, confidence_level=record.margins.confidence_level)


def _cell(payload: tuple[StudyRecord, pd.DataFrame, tuple[str, str, str], int]) -> dict[str, Any]:
    """One implementation-scenario-estimand verdict, as a picklable unit of work."""
    record, group, key, seed = payload
    implementation, scenario, estimand = key
    margins = record.margins
    inference = group["inference_estimate"].to_numpy(dtype=float)
    std_errors = group["std_error"].to_numpy(dtype=float)
    scale = str(group["inference_scale"].iloc[0])
    if record.truth_varies_by_replicate:
        # Each row's own truth, on the identity scale the schema requires.  The SE ratio then
        # reads the spread of the error, which is the spread the reported SE estimates.
        errors = inference - group["truth"].to_numpy(dtype=float)
        spread = errors
    else:
        truth = float(group["truth"].iloc[0])
        errors = inference - truth_on_inference_scale(estimand, truth, scale)
        spread = inference
    replicates = len(group)

    bias = standardized_bias_verdict(
        errors,
        margin=margins.standardized_bias,
        confidence_level=margins.confidence_level,
    )
    covered = int(group["covered"].sum())
    coverage = clopper_pearson(covered, replicates, confidence_level=margins.confidence_level)
    if implementation == "cleverly-missingness-tilt":
        shown = ~np.isnan(std_errors)
        spread, std_errors = spread[shown], std_errors[shown]
    ratio = (
        se_ratio_interval(spread, std_errors, record=record, seed=seed)
        if len(spread) > 1
        else Interval(np.nan, np.nan)
    )
    se_calibrated = ratio.within(*margins.se_ratio_sanity)
    coverage_valid = bool(coverage.low >= margins.coverage_floor)
    point_only = scenario in record.point_only_scenarios
    # A point-only cell's coverage and SE ratio are published and read by no verdict.
    extra = {"point_only": point_only} if record.point_only_scenarios else {}
    # A reported stress row publishes its legs and passes by declaration.
    reported = scenario in record.reported_scenarios
    if record.reported_scenarios:
        extra["reported"] = reported
    return {
        "implementation": implementation,
        "scenario": scenario,
        "estimand": estimand,
        "replicates": replicates,
        "confidence_level": margins.confidence_level,
        "inference_scale": scale,
        "bias": bias.bias,
        "bias_ci_lower": bias.interval.low,
        "bias_ci_upper": bias.interval.high,
        "bias_margin": bias.margin,
        "standardized_bias": bias.standardized,
        "bias_equivalent": bias.equivalent,
        "coverage": covered / replicates,
        "coverage_ci_lower": coverage.low,
        "coverage_ci_upper": coverage.high,
        "coverage_floor": margins.coverage_floor,
        "coverage_valid": coverage_valid,
        "over_covered": bool(coverage.low > margins.over_coverage_ceiling),
        "se_ratio": float(np.mean(std_errors) / np.std(spread, ddof=1))
        if len(spread) > 1
        else np.nan,
        "se_ratio_ci_lower": ratio.low,
        "se_ratio_ci_upper": ratio.high,
        "se_ratio_resolution": ratio.resolution(1.0),
        "se_ratio_margin_lower": margins.se_ratio_sanity[0],
        "se_ratio_margin_upper": margins.se_ratio_sanity[1],
        "se_calibrated": se_calibrated,
        "passed": bool(
            reported or (bias.equivalent and (point_only or (coverage_valid and se_calibrated)))
        ),
        **extra,
    }


def independent_performance_tests(
    rows: pd.DataFrame,
    *,
    record: StudyRecord,
    n_jobs: int = STUDY_JOBS,
) -> pd.DataFrame:
    """Test each implementation against known truth with pre-declared margins.

    Three claims, each bounded by a margin rather than tested against zero:

    *bias* -- the Student interval for the error on the reported scale lies within
    ``standardized_bias`` empirical standard deviations of zero;

    *coverage* -- the exact interval's lower endpoint clears ``coverage_floor``.  One-sided
    on purpose.  Asking the coverage interval to *contain* the nominal rate is a test of
    exact nominal coverage, which no estimator with a finite-sample remainder satisfies, so
    it starts failing as soon as the Monte Carlo error drops below the real shortfall --
    that is, it punishes the study for adding replications.  Whether the interval is valid
    is the question; whether it is valid to the third decimal is not;

    *reported standard error* -- a two-sided sanity band, no tighter than the coverage floor
    implies, with the resolution it achieved recorded beside it so the band cannot be read as
    a tighter calibration claim than the replication count supports.
    """
    cells = list(rows.groupby(CELL_KEYS, sort=True))
    payloads = [
        (
            (
                record,
                group,
                (str(key[0]), str(key[1]), str(key[2])),
                stream_seed(record, "performance", str(key[0]), str(key[1]), str(key[2])),
            ),
        )
        for key, group in cells
    ]
    return with_counts(
        rows, pd.DataFrame.from_records(map_parallel(_cell, payloads, n_jobs=n_jobs))
    )
