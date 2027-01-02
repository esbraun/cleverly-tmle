"""Shared verdict policy for repeated-sampling property studies.

Concrete study modules own their laws, learners, cells, and study-specific thresholds.  This
module owns the cross-study rate, power, calibration, and table-finalization rules so no method
family depends on another method family's study module to publish the same claim.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal, overload

import numpy as np
import pandas as pd

from cleverly.data import CausalData
from cleverly.utils.quantiles import beta_quantile
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence.inference import (
    Interval,
    clopper_pearson,
    percentile_interval,
    standardized_bias_verdict,
)
from tests.studies.evidence.properties import (
    PairedSpreadRatio,
    PropertyCell,
    Rate,
    cell_groups,
    coverage_gain_interval,
    largest_standardized_value,
    paired_displacement,
    paired_se_ratio_interval,
    rate,
    ratio_intervals,
    require_accounted,
    se_ratio_interval,
    spread_values,
    standardized_bias,
    standardized_bias_draws,
    summarize_cells,
    summary_interval,
)
from tests.studies.evidence.registry import Margins, StudyRecord
from tests.studies.evidence.replication import Witness
from tests.studies.evidence.seeds import stream_seed
from tests.studies.evidence.simultaneous import BAND as SIMULTANEOUS_BAND
from tests.studies.evidence.simultaneous import FAMILY as SIMULTANEOUS_FAMILY
from tests.studies.evidence.simultaneous import (
    REFERENCE_CONTROL,
    REFERENCE_ROLE,
    SCALE_CONTROL,
    SCALE_GAIN_FLOOR,
    SCALE_ROLE,
    T_BAND,
)

#: The informative-failure witness every property module declares as ``PROPERTY_WITNESS``
#: (RM39b2 rev 3, D3'f): the most extreme observation of a lost replicate's draw, placed among
#: the survivors' by the accounting.  Reported, not gated.
SAMPLE_WITNESS = Witness("largest absolute standardized value", largest_standardized_value)

#: The contraction rate predicted by root-n asymptotics, the slower alternative the study must
#: exclude, and the equivalence margin halfway between them.
ROOT_N_SLOPE = -0.5
EXCLUDED_SLOPE = -0.25
ROOT_N_SLOPE_MARGIN = 0.125

#: The property family the bias-contraction ladder publishes under, in the replication rows it
#: reads and in the summary rows it writes.  One name rather than four literals: the family is
#: read once to select the ladder, once to fit each slope, and twice more to name the published
#: row, so a family spelled four times is a family that can be renamed in three of them.
CONTRACTION_FAMILY = "double_robust_contraction"

#: The scenario label whose arm is the control, everywhere a nuisance regime names an arm.
#:
#: The label carries an *inverted* rule.  Every other scenario has to establish that its bias
#: contracts, and this one has to establish that it does not, because an inconsistent estimator
#: is what the family exists to exclude.  Spelled at the point of use, the inversion is a
#: literal comparison a future study could satisfy by accident: name a positive regime
#: ``both_wrong`` and its verdict silently flips, publishing an estimator that stopped
#: contracting as a pass.  :func:`control_role` is the one place the mapping is stated.
CONTROL_SCENARIO = "both_wrong"

#: The nuisance regimes the contraction ladder is fitted over.
#:
#: Result-determining, and shared rather than declared per study for that reason.  The tuple
#: decides which cells the ladder draws, which of them publishes a fitted slope, and which
#: :func:`~tests.studies.evidence.seeds.stream_seed` stream each slope is resampled from, since
#: the stream is labelled by the scenario.  Both DR-TMLE contraction studies declared a
#: byte-identical tuple, which is a declaration that could be changed in one of them.
CONTRACTION_SCENARIOS = ("outcome_correct", "treatment_correct", "both_wrong")

#: A power control must reject often enough that an inert test cannot pass the type-I cell.
MINIMUM_POWER = 0.80


def design_power(contrast: float, efficiency_sd: float, n: int, alpha: float = 0.05) -> float:
    """The two-sided Wald power at ``n`` of an efficient estimator of ``contrast``.

    This is the exact-law power a power cell is sized from before any run: the declared
    contrast against the efficiency bound's standard error at the cell's size.
    """
    from scipy.stats import norm

    critical = float(norm.ppf(1.0 - alpha / 2.0))
    ratio = abs(contrast) / (efficiency_sd / np.sqrt(n))
    return float(norm.cdf(ratio - critical) + norm.cdf(-ratio - critical))


def power_cell_pass_probability(
    power: float, replicates: int, *, confidence_level: float = 0.99
) -> float:
    """The probability that the exact lower endpoint of the rejection rate clears the floor.

    The power rule passes a cell when the Clopper-Pearson lower endpoint of its rejection rate
    is at least :data:`MINIMUM_POWER`.  At a true rejection probability ``power`` over
    ``replicates`` replications this is a binomial tail.
    """
    from scipy.stats import binom

    successes = np.arange(1, replicates + 1)
    tail = (1.0 - confidence_level) / 2.0
    lower = beta_quantile(tail, successes, replicates - successes + 1)
    passing = successes[lower >= MINIMUM_POWER]
    if passing.size == 0:
        return 0.0
    return float(binom.sf(int(passing.min()) - 1, replicates, power))


#: The family of a warning rule's false-warning rate.  A positive cell holds a law on which
#: the warning is false, and it must establish that the rate stays at or below the type-I
#: ceiling.  A control applies another rule to the same fits, and it must establish that its
#: rate lies above that ceiling, so the instrument can fail.  Detection belongs to ``power``.
WARNING_RATE_FAMILY = "warning_rate"

#: How far a ``double_robustness`` cell's reported standard error may sit from the sampling
#: spread it estimates, before the cell stops describing the union model it names.
#:
#: An order of magnitude, and deliberately *not* :attr:`~Margins.se_ratio_sanity`.  Every cell in
#: this family fits at least one nuisance wrong on purpose, so its influence curve is not the
#: efficient one and no theory predicts that the standard error it reports is calibrated.  The
#: register shows that departure is real and points both ways: the end-of-study longitudinal
#: row's ``static__outcome_correct`` reports 0.61 beside a coverage of 0.7708, and the
#: stochastic-regime row's ``outcome_correct`` reports 2.31 beside a coverage of 1.0000.  Both
#: are the union model behaving as the theory allows, and
#: :attr:`~Margins.over_coverage_ceiling` already records that conservative inference is
#: reported rather than failed.  Holding this family to the calibrated screen would publish a
#: defect that neither estimator has.
#:
#: What the band excludes is a fit that collapsed.  A univariate guard regression handed a
#: constant single regressor reported a standard error 87.6 times its own empirical spread, and
#: the ``both_wrong`` control passed anyway, because the verdict read the bias and nothing read
#: the reported error at all.  A misspecified nuisance is still a regression whose influence
#: curve has the scale of the data.  Two orders of magnitude is a numerical failure wearing a
#: misspecification's name, and the bias verdict beside it is then evidence about the failure
#: rather than about the union model.
#:
#: The screen therefore binds on no registered cell, which is what a screen should do.  It is a
#: rule nothing can fail until something breaks, so
#: ``test_a_collapsed_reported_error_fails_the_union_model_cells`` mutates a committed cell and
#: requires the verdict to move.
UNION_MODEL_SE_BAND = (0.1, 10.0)

#: Property families whose bias claims describe a union model.  Each family answers to the
#: same reported-error scale screen even when its study uses a more specific public name.
UNION_MODEL_FAMILIES = frozenset(
    {
        "double_robustness",
        "cde_robustness",
        "mar_robustness",
        "robustness_contract",
        "corrected_mar_inference",
    }
)

#: The three margins the ``crossfit_overfitting`` family answers to.  Shared rather than owned
#: by the study that first declared them: four families now make the same three statements
#: about a paired cross-fit and in-sample arm, and a margin written four times is a margin
#: that can be moved in one place and left stale in three.
#:
#: ``OVERFIT_SE_FLOOR`` is the cross-fit arm's floor, and the sanity band's *upper* limit is
#: its ceiling, so the arm is held to the same screen as any other estimator rather than to a
#: bound this family invented.  ``OVERFIT_SE_CONTROL_CEILING`` is what the in-sample arm must
#: fall below for the control to be the failure it claims to be.
OVERFIT_SE_FLOOR = 0.85
OVERFIT_SE_CONTROL_CEILING = 0.75
OVERFIT_COVERAGE_GAIN = 0.15

#: The two margins the ``clustered_inference`` family answers to.  Beside the overfitting
#: block for the reason that block gives: both families make the same three statements about
#: a positive cell, a deliberately wrong control, and the coverage the pair buys, so
#: :func:`_paired_cell_verdicts` states the rule once and the margins it reads live in one
#: module rather than inside a single study.
#:
#: The positive arm answers to :attr:`~Margins.calibration_se_ratio` and
#: :attr:`~Margins.calibration_coverage`, the band every calibrated cell answers to, so this
#: family declares no floor of its own.  ``CLUSTER_ROBUST_CONTROL_SE_CEILING`` is what the
#: IID control must fall below for the control to be the failure it claims to be, and
#: ``CLUSTERED_COVERAGE_GAIN`` is the coverage the cluster-robust variance has to buy over
#: that control on the same draws.
CLUSTER_ROBUST_CONTROL_SE_CEILING = 0.80
CLUSTERED_COVERAGE_GAIN = 0.03

#: Columns every study family's property summary carries, whatever else it adds.
SHARED_COLUMNS = (
    "rate_sizes",
    "slope",
    "slope_ci_lower",
    "slope_ci_upper",
    "se_ratio_ci_lower",
    "se_ratio_ci_upper",
)

#: What a calibration cell publishes in addition when the study can supply an exact efficiency
#: bound.  Added to the summary only for such a study, so a report that claims nothing about
#: the bound does not carry six empty columns saying it might have.
EFFICIENCY_COLUMNS = (
    "efficiency_empirical_ratio",
    "efficiency_empirical_ci_lower",
    "efficiency_empirical_ci_upper",
    "efficiency_reported_ratio",
    "efficiency_reported_ci_lower",
    "efficiency_reported_ci_upper",
)


def control_role(scenario: str) -> str:
    """Which arm a nuisance regime is, read off the scenario label it publishes under.

    Shared rather than spelled per cell builder, for the reason
    :data:`CONTROL_SCENARIO` gives: the mapping is an inversion, and an inversion spelled at
    every builder is one that can be left stale at all but one of them.  A study whose control
    carries a different label states its own rule instead of calling this.

    Parameters
    ----------
    scenario : str
        The nuisance regime the cell was fitted under.

    Returns
    -------
    str
        ``"control"`` for :data:`CONTROL_SCENARIO`, and ``"positive"`` for every other label.
    """
    return "control" if scenario == CONTROL_SCENARIO else "positive"


def robustness_verdicts(summary: pd.DataFrame, *, family: str) -> None:
    """Apply the shared bias and reported-error rule to one union-model family."""
    if family not in UNION_MODEL_FAMILIES:
        raise ValueError(f"{family!r} is not a declared union-model property family")
    robustness = summary["property"] == family
    scaled = summary["se_ratio"].between(*UNION_MODEL_SE_BAND)
    positive = robustness & (summary["role"] == "positive")
    summary.loc[positive, "passed"] = summary.loc[positive, "bias_equivalent"] & scaled
    control = robustness & (summary["role"] == "control")
    summary.loc[control, "passed"] = summary.loc[control, "bias_discriminated"] & scaled


def bias_role_verdicts(summary: pd.DataFrame, *, families: Sequence[str]) -> None:
    """Read each bias row by its role: a positive on its equivalence endpoint, a control beyond.

    A bias control is a number, not a fit with an interval, so its row carries a unit standard
    error and only its bias is read.  A module that calls this declares
    :func:`bias_role_rule` with the same families in its ``PROPERTY_RULES``.

    Parameters
    ----------
    summary : pandas.DataFrame
        The summary, whose ``passed`` column is written in place.
    families : sequence of str
        The bias families.

    Raises
    ------
    ValueError
        When a row of one of ``families`` has a role other than positive or control.
    """
    for family in families:
        member = summary["property"] == family
        positive = member & (summary["role"] == "positive")
        control = member & (summary["role"] == "control")
        summary.loc[positive, "passed"] = summary.loc[positive, "bias_equivalent"]
        summary.loc[control, "passed"] = summary.loc[control, "bias_discriminated"]
        unknown = member & ~summary["role"].isin(("positive", "control"))
        if unknown.any():
            raise ValueError(f"{family} cells need a positive or control role")


def signed_bias_verdicts(
    summary: pd.DataFrame, *, families: Sequence[str], side: Callable[[str, str], int]
) -> None:
    """:func:`bias_role_verdicts`, with each control read on its declared side.

    A control passes only when its 99% bias interval lies wholly beyond the margin in the
    direction ``side(family, cell)`` gives (``+1`` or ``-1``, the sign of its predicted limit):
    a control beyond the margin on the other side is a sign or mask defect to diagnose, not a
    detected failure.  A module that calls this declares :func:`signed_bias_rule` with the same
    families and side in its ``PROPERTY_RULES``.

    Parameters
    ----------
    summary : pandas.DataFrame
        The summary, whose ``passed`` column is written in place.
    families : sequence of str
        The bias families.
    side : Callable
        The declared side of a control row, from its family and cell.
    """
    bias_role_verdicts(summary, families=families)
    for family in families:
        control = (summary["property"] == family) & (summary["role"] == "control")
        for index in summary.index[control]:
            row = summary.loc[index]
            if side(family, str(row["cell"])) > 0:
                beyond = row["bias_ci_lower"] > row["bias_margin"]
            else:
                beyond = row["bias_ci_upper"] < -row["bias_margin"]
            summary.loc[index, "passed"] = bool(row["passed"]) and bool(beyond)


def signed_bias_rule(family: str, side: Callable[[str, str], int]) -> pf.FamilyRule:
    """The rule of :func:`signed_bias_verdicts` for one family.

    Parameters
    ----------
    family : str
        A family the module passes to :func:`signed_bias_verdicts`.
    side : Callable
        The same declared side.

    Returns
    -------
    FamilyRule
        The rule.
    """
    return pf.FamilyRule(
        families=frozenset({family}),
        shared="signed_bias_verdicts",
        clauses=(
            pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
            pf.bias_clause(
                "bias discriminated on the declared side",
                kind="beyond",
                applies=pf.roles("control"),
                side=lambda ctx, row: side(family, str(row["cell"])),
            ),
        ),
    )


def bias_role_rule(families: Sequence[str]) -> pf.FamilyRule:
    """The rule of :func:`bias_role_verdicts` for ``families``.

    Parameters
    ----------
    families : sequence of str
        The families the module passes to :func:`bias_role_verdicts`.

    Returns
    -------
    FamilyRule
        The rule.
    """
    return pf.FamilyRule(
        families=frozenset(families),
        shared="bias_role_verdicts",
        clauses=(
            pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
            pf.bias_clause("bias discriminated", kind="beyond", applies=pf.roles("control")),
        ),
    )


def apply_shared_verdicts(
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    extra_columns: Sequence[str] = (),
    rate_labels: Sequence[str] = ("",),
    efficiency_bounds: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Every cell the study families share, plus the two rate rows they both publish.

    Each verdict is an interval statement against a margin declared before the run.  For the
    double-robustness cells that means the positive cells must establish that the bias is
    *inside* the margin and the both-wrong control must establish that it is *outside* it --
    the same instrument in both directions, so neither can be passed by a study too small to
    say anything.  Every cell of that family answers to :data:`UNION_MODEL_SE_BAND` as well,
    because a bias endpoint says nothing about the union model when the fit that produced it
    reported an error two orders of magnitude off its own spread.

    Shared rather than copied per study: several method families publish these rules, so a
    verdict written twice is a verdict that can be *changed* once.  The caller supplies whatever
    further columns its own cells publish, because the rate rows are built from the summary's
    columns and have to be built after they all exist.

    ``rate_labels`` is for a study that reports the same size ladder for more than one
    parameter -- the longitudinal report runs one for a static contrast and one for a dynamic
    rule.  Each label selects the cells named ``f"{label}__..."`` and publishes its own pair
    of rate rows under the same prefix.  The default single empty label is the one-parameter
    case and reproduces the unprefixed cell names and seeds exactly.

    ``efficiency_bounds`` maps each of those labels to an independently computed
    :math:`\\sqrt{E_P[D^*(O)^2]}` -- available on a finite-support law, where it comes off a
    Gateaux derivative rather than off anything the estimator reports.  Given one, the six
    :data:`EFFICIENCY_COLUMNS` are filled from the *same* draws as the SE ratio, so the three
    published intervals agree with the arithmetic relating them.  The verdict stays the
    caller's: the band a ratio has to sit inside belongs to the study that can compute a bound
    at all.
    """
    margins = record.margins
    varies = record.truth_varies_by_replicate
    summary = summarize_cells(
        rows,
        margin=margins.standardized_bias,
        confidence_level=margins.confidence_level,
        alpha=margins.alpha,
        truth_varies=varies,
    )
    efficiency = () if efficiency_bounds is None else EFFICIENCY_COLUMNS
    for column in (*SHARED_COLUMNS, *efficiency, *extra_columns):
        summary[column] = np.nan
    summary["passed"] = False
    # Object dtype, not the NaN float the numeric columns above get: a property with a
    # cross-row claim writes booleans into this, and ``.loc`` will not put one into a
    # float64 column.  ``None`` means "no joint claim beyond this row's own", which
    # :func:`finish` resolves.
    summary["property_passed"] = pd.Series([None] * len(summary), dtype=object, index=summary.index)

    robustness_verdicts(summary, family="double_robustness")

    efficiency = summary["property"] == "root_n_and_efficiency"
    # Both roles answer to the same screen, and each keeps its own bias endpoint.  A positive
    # cell claims the bias is inside the margin and a control claims it is outside, but neither
    # is a claim about the union model unless the fit reported an error on the scale of its own
    # spread.  The control is where this was found: it is the arm whose bias endpoint a
    # collapsed nuisance cannot fail, so bias alone published a pass for a cell that reported
    # 87.6 times its empirical spread.
    sizes = efficiency & (summary["role"] == "positive")
    summary.loc[sizes, "passed"] = (
        (summary.loc[sizes, "coverage_ci_lower"] >= margins.coverage_floor)
        & summary.loc[sizes, "se_ratio"].between(*margins.se_ratio_sanity)
        & summary.loc[sizes, "bias_equivalent"]
    )
    # A size retained as a control is one whose inference the study does not claim -- the
    # smallest rung of a ladder that still has to be fitted for the rate.  What it must do is
    # *resolve*: land its exact coverage interval clear of nominal on one side or the other.
    # Below, and the study has established a small-sample limitation and published it rather
    # than widening a margin until it disappeared.  Above the floor, and the estimator turned
    # out to be adequate there after all, which is a result and not a failure -- a control
    # written as "must undercover" fails the day the code improves, which is the one direction
    # a gate must never point.  An interval straddling nominal is what fails, because it is
    # the case that says nothing in either direction.
    small = efficiency & (summary["role"] == "control")
    summary.loc[small, "passed"] = (
        summary.loc[small, "coverage_ci_upper"] < 1.0 - margins.alpha
    ) | (summary.loc[small, "coverage_ci_lower"] >= margins.coverage_floor)

    calibration = summary["property"] == "interval_calibration"
    groups = cell_groups(rows, "interval_calibration")
    for cell in sorted(summary.loc[calibration, "cell"]):
        ratio = ratio_columns(
            summary, groups[cell], record, "interval_calibration", cell, efficiency_bounds
        )
        mask = calibration & (summary["cell"] == cell)
        row = summary.loc[mask].iloc[0]
        coverage = Interval(float(row["coverage_ci_lower"]), float(row["coverage_ci_upper"]))
        # Two-sided, and both halves needed.  A reported standard error inflated by a
        # constant keeps coverage inside its band while failing the ratio; a curve that is
        # right on average but wrong replication by replication does the reverse.
        summary.loc[mask, "passed"] = bool(
            ratio.within(*margins.calibration_se_ratio)
            and coverage.within(*margins.calibration_coverage)
        )

    null = summary["property"] == "type_i_error"
    # One-sided: a test that over-rejects is invalid, and one that under-rejects is
    # conservative.  The power cell below is what stops "never rejects" from passing here.
    summary.loc[null, "passed"] = (
        summary.loc[null, "rejection_ci_upper"] <= margins.alpha + margins.type_i_margin
    ) & (summary.loc[null, "coverage_ci_lower"] >= margins.coverage_floor)

    power = summary["property"] == "power"
    summary.loc[power, "passed"] = summary.loc[power, "rejection_ci_lower"] >= MINIMUM_POWER

    warning_rate_verdicts(summary, margins)

    rates: list[dict[str, Any]] = []
    ladder = rows.loc[rows["property"] == "root_n_and_efficiency"]
    for label in rate_labels:
        prefix = f"{label}__" if label else ""
        selected = ladder.loc[ladder["cell"].str.startswith(prefix)]
        for statistic, suffix in (("spread", "empirical_sd"), ("reported", "reported_se")):
            _rate_row(
                rates,
                selected,
                record,
                summary.columns,
                label=label,
                cell=f"{prefix}{suffix}",
                statistic=statistic,
                suffix=suffix,
            )
    return summary, rates


def warning_rate_verdicts(summary: pd.DataFrame, margins: Margins) -> None:
    """Read each :data:`WARNING_RATE_FAMILY` cell against the side its role must establish.

    One ceiling, the type-I one, read from both sides.  A positive cell passes when the upper
    end of its exact rejection interval is at or below ``alpha + type_i_margin``.  A control
    passes when the lower end lies above it.  Unlike ``type_i_error``, the family reads no
    coverage, because its rows test a warning and not an interval for the estimand.
    """
    ceiling = margins.alpha + margins.type_i_margin
    family = summary["property"] == WARNING_RATE_FAMILY
    positive = family & (summary["role"] == "positive")
    summary.loc[positive, "passed"] = summary.loc[positive, "rejection_ci_upper"] <= ceiling
    control = family & (summary["role"] == "control")
    summary.loc[control, "passed"] = summary.loc[control, "rejection_ci_lower"] > ceiling
    unknown = family & ~summary["role"].isin(("positive", "control"))
    if unknown.any():
        raise ValueError(f"{WARNING_RATE_FAMILY} cells need a positive or control role")


def fitted_rate_row(
    rows: pd.DataFrame,
    record: StudyRecord,
    columns: Any,
    *,
    ladder_property: str,
    property_name: str,
    cell: str,
    role: str,
    statistic: str,
    seed_labels: Sequence[str],
    verdict: Callable[[Rate], bool],
) -> dict[str, Any]:
    """One fitted slope over a size ladder, shaped as a published summary row.

    The fit and the row shape are here; the *rule* the slope answers to is the caller's,
    because a rate row means different things to different families.  Root-n contraction of a
    sampling spread has a predicted exponent and a slower alternative to exclude, while a
    bias-contraction claim only has to establish a direction.  Trying to state both as one
    threshold would produce a rule neither family wanted.

    Shared because the alternative is what this function replaced: a second family fitting a
    slope copied the seed derivation, the bootstrap arguments, the ``rate_sizes`` formatting
    and all nine row keys, so the published schema for a rate row existed twice and could be
    changed in one of them.

    Parameters
    ----------
    rows : pandas.DataFrame
        The ladder's replication rows, already restricted to this cell's arm.  The row's
        ``failed_replicates`` is the sum of the rungs' stamped failures.
    record : StudyRecord
        Supplies the resampling budget, the confidence level and the seed stream.
    columns : Any
        The summary's columns, so the row carries every one the table publishes.
    ladder_property : str
        The property the ladder's replication rows are filed under.  Not always the label the
        row publishes: the root-n ladder is filed under ``root_n_and_efficiency`` and its
        fitted slope publishes as ``root_n_rate``, so a single name would have to be wrong in
        one place or the other.
    property_name, cell, role : str
        How the row is named and which direction its verdict points.
    statistic : str
        Which quantity contracts -- see :func:`~tests.studies.evidence.properties.rate`.
    seed_labels : Sequence[str]
        Labels naming this row's resampling stream, after the property name.
    verdict : Callable[[Rate], bool]
        The family's rule, applied to the fitted rate.

    Returns
    -------
    dict[str, Any]
        The published row.
    """
    margins = record.margins
    fitted = rate(
        rows,
        property_name=ladder_property,
        statistic=statistic,
        bootstrap_replicates=margins.bootstrap_replicates,
        confidence_level=margins.confidence_level,
        seed=stream_seed(record, *seed_labels),
        truth_varies=record.truth_varies_by_replicate,
    )
    sizes = sorted({int(value) for value in rows["n"]})
    row: dict[str, Any] = dict.fromkeys(columns, np.nan)
    row.update(
        {
            "property": property_name,
            "cell": cell,
            "role": role,
            "n": max(sizes),
            "replicates": len(rows),
            # The slope is fitted across all the sizes.  ``n`` and ``replicates`` above
            # are the largest and the sum, which read as one big cell; this is what the
            # published table shows instead.
            "rate_sizes": ";".join(f"{size:,}" for size in sizes),
            # The rungs' recorded failures, which the driver stamps on their rows (RM39 b2).
            "failed_replicates": int(
                rows.groupby("cell", sort=True)["failed_replicates"].first().sum()
            ),
            "slope": fitted.slope,
            "slope_ci_lower": fitted.interval.low,
            "slope_ci_upper": fitted.interval.high,
            "passed": bool(verdict(fitted)),
        }
    )
    return row


def contraction_verdicts(summary: pd.DataFrame, record: StudyRecord) -> None:
    """Each ladder rung's own claim: does the interval still cover at this size?

    The rung is *not* judged on its bias.  ``double_robustness`` already judges the bias
    against the equivalence margin, and repeating that verdict at three more sizes would
    publish the same red cell four times without adding a statement.  What a rung adds is
    whether the interval remains usable as ``n`` grows in a one-correct regime, and the
    control adds the case where it must not.

    The rung's coverage claim is read at its declared replication budget, and the extra draws
    serve the slope alone.  A larger budget narrows the exact interval around the true
    coverage and can resolve an inconclusive verdict.  RM18 declared the extra draws for the
    slope, not for the rung's coverage claim.  A rung raised so the fitted slope resolves
    therefore reaches this function truncated to the budget it published, which
    ``verdict_replicates`` of
    :func:`summarize_contraction_properties` does, and the summary's ``replicates`` column
    reports the truncated count rather than the rows in the artifact.

    Shared rather than copied per study: the ``canonical-drtmle`` and
    ``canonical-multi-arm-drtmle`` studies both publish this family, and a verdict written
    twice is a verdict that can be *changed* once.  Only the ladder's sizes and its
    replication budget belong to the study.

    Parameters
    ----------
    summary : pandas.DataFrame
        The cell summary, which this writes ``passed`` on for the ladder's rungs alone.
    record : StudyRecord
        Supplies the coverage floor each rung is read against.
    """
    margins = record.margins
    ladder = summary["property"] == CONTRACTION_FAMILY
    positive = ladder & (summary["role"] == "positive")
    summary.loc[positive, "passed"] = (
        summary.loc[positive, "coverage_ci_lower"] >= margins.coverage_floor
    )
    control = ladder & (summary["role"] == "control")
    summary.loc[control, "passed"] = (
        summary.loc[control, "coverage_ci_upper"] < margins.coverage_floor
    )


def _contracts(fitted: Rate) -> bool:
    """Whether the fitted slope establishes that the bias shrinks with ``n`` at all.

    A *direction*, not an exponent.  Three points give a wide interval, so requiring the
    second-order ``-1`` would fail a correct estimator on Monte Carlo error; requiring the
    whole interval below zero is what this ladder can actually support.  It establishes
    contraction over the measured sizes and does not identify the term that produced it.
    """
    return bool(fitted.interval.high < 0.0)


def contraction_rates(
    rows: pd.DataFrame,
    record: StudyRecord,
    columns: Any,
    *,
    scenarios: Sequence[str] = CONTRACTION_SCENARIOS,
) -> list[dict[str, Any]]:
    """One fitted contraction slope per scenario, as a published row.

    A positive scenario must establish that its bias contracts.  The control must fail to,
    and that is the half that gives the family teeth -- an inconsistent estimator's bias does
    not shrink with ``n``, so its slope interval straddles zero and a rule that only asked the
    positives to contract could be passed by an implementation that had stopped estimating
    anything.

    Shared rather than copied per study: the ``canonical-drtmle`` and
    ``canonical-multi-arm-drtmle`` studies both publish this family, and the seed stream, the
    set of scenarios and the inverted control rule are what a second copy could change in one
    place alone.

    Parameters
    ----------
    rows : pandas.DataFrame
        Every replication row the study emitted.  The ladder's own rows are selected here.
    record : StudyRecord
        Supplies the resampling budget, the confidence level and the seed stream.
    columns : Any
        The summary's columns, so each row carries every one the table publishes.
    scenarios : Sequence[str], optional
        The nuisance regimes to fit, one published row each.  Defaults to
        :data:`CONTRACTION_SCENARIOS`, which is what both studies declare.

    Returns
    -------
    list[dict[str, Any]]
        One published row per scenario.
    """
    ladder = rows.loc[rows["property"] == CONTRACTION_FAMILY]
    return [
        fitted_rate_row(
            ladder.loc[ladder["cell"].str.startswith(f"{scenario}_n")],
            record,
            columns,
            ladder_property=CONTRACTION_FAMILY,
            property_name=CONTRACTION_FAMILY,
            cell=f"rate_{scenario}",
            role=control_role(scenario),
            statistic="bias",
            seed_labels=(CONTRACTION_FAMILY, scenario),
            verdict=(
                (lambda fitted: not _contracts(fitted))
                if scenario == CONTROL_SCENARIO
                else _contracts
            ),
        )
        for scenario in scenarios
    ]


def _at_verdict_budget(rows: pd.DataFrame, verdict_replicates: int | None) -> pd.DataFrame:
    """Restore every contraction rung to the replication budget its own verdict is read at.

    A rung's coverage verdict is a one-sided exact interval against a fixed floor.  A rung
    whose budget was raised to resolve the fitted slope would also change its coverage gate
    with replications that claim never declared.  This returns the frame the *verdicts* are
    computed from: the replications ``0 .. verdict_replicates - 1`` of every cell of
    :data:`CONTRACTION_FAMILY`, ordered by ``replicate``, and every other family untouched.
    The slope is fitted from the full rows because its larger budget was declared for that
    purpose.

    A rung keeps the ids below the budget and never refills a lost one from a later id, so a
    lost replicate cannot change which replications the verdict reads.  ``requested_replicates``
    is rewritten to the truncated budget and ``failed_replicates`` to the ids below it that the
    rung lost, because the published ``replicates`` column and
    :func:`~tests.studies.evidence.properties.require_accounted` both read them.  A loss at an
    id at or above the budget therefore leaves the rung's verdict at no failures; the slope
    row counts it.  The full ladder is checked first, so a rung whose gap its failure records
    do not explain still fails rather than being hidden by the truncation.
    """
    if verdict_replicates is None:
        return rows
    if verdict_replicates < 1:
        raise ValueError(f"verdict_replicates must be positive, not {verdict_replicates}")
    ladder = rows["property"] == CONTRACTION_FAMILY
    if not ladder.any():
        raise ValueError(
            f"verdict_replicates={verdict_replicates} was declared, but these rows publish no "
            f"{CONTRACTION_FAMILY} family whose verdicts it could be read at"
        )
    require_accounted(rows.loc[ladder])
    rungs = []
    for cell, group in rows.loc[ladder].groupby("cell", sort=True):
        requested = int(group["requested_replicates"].iloc[0])
        if requested < verdict_replicates:
            raise ValueError(
                f"{CONTRACTION_FAMILY}/{cell} requested {requested} replications, fewer than "
                f"the {verdict_replicates} its own verdict is declared to be read at"
            )
        rung = group.loc[group["replicate"] < verdict_replicates].sort_values("replicate").copy()
        rung["requested_replicates"] = verdict_replicates
        rung["failed_replicates"] = verdict_replicates - len(rung)
        rungs.append(rung)
    return pd.concat([rows.loc[~ladder], *rungs], ignore_index=True)


@overload
def summarize_contraction_properties(
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    scenarios: Sequence[str] = CONTRACTION_SCENARIOS,
    extra_columns: Sequence[str] = (),
    verdict_replicates: int | None = None,
    return_parts: Literal[False] = False,
) -> pd.DataFrame: ...


@overload
def summarize_contraction_properties(
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    scenarios: Sequence[str] = CONTRACTION_SCENARIOS,
    extra_columns: Sequence[str] = (),
    verdict_replicates: int | None = None,
    return_parts: Literal[True],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]: ...


def summarize_contraction_properties(
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    scenarios: Sequence[str] = CONTRACTION_SCENARIOS,
    extra_columns: Sequence[str] = (),
    verdict_replicates: int | None = None,
    return_parts: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[dict[str, Any]]]:
    """The whole published summary for a study whose extra family is the contraction ladder.

    The shared cells, the ladder's per-rung coverage verdicts, the shared root-n rate rows and
    the ladder's own fitted slopes.  The order is the order they have to be computed in: a rate
    row is built from the summary's columns, so it comes after every verdict that adds one.
    :func:`finish` then puts the table in its published order.

    Shared rather than copied per study: ``canonical-drtmle`` and
    ``canonical-multi-arm-drtmle`` composed these four calls identically, so the composition
    was a fifth thing that could be changed in one study and left stale in the other.  It is
    kept out of :func:`apply_shared_verdicts`, which already carries three optional axes and
    is called by every study, including the many that publish no ladder at all.

    ``return_parts`` is the seam a study needs when it publishes a family this function
    does not know about.  :func:`finish` is terminal, so a study that has one more verdict
    to write asks for the unfinished parts and calls :func:`finish` itself.  The default
    keeps the single-call form every current caller uses, and both defaults leave the
    published table byte-identical to what a caller that passed neither already produced.

    ``verdict_replicates`` is the asymmetry a ladder with uneven rungs needs, and only such a
    study passes it.  The rung's coverage claim is read at its declared budget, and the extra
    draws serve the slope alone.  A rung whose budget was raised to resolve the slope would
    otherwise change its coverage gate with replications the claim never declared.  Given a
    number, every
    cell summary of the :data:`CONTRACTION_FAMILY` family is computed from that cell's first
    ``verdict_replicates`` replications and publishes that count in ``replicates``, while
    :func:`contraction_rates` keeps every row and publishes the total the fit consumed.  A
    study whose rungs all run the same budget passes nothing and is unchanged.

    Parameters
    ----------
    rows : pandas.DataFrame
        Every replication row the study emitted.
    record : StudyRecord
        The study's own record, which supplies every margin and every seed stream.
    scenarios : Sequence[str], optional
        The nuisance regimes the ladder is fitted over.  Defaults to
        :data:`CONTRACTION_SCENARIOS`.
    extra_columns : Sequence[str], optional
        Columns a study's own verdicts write, added to the summary before any of them run.
    verdict_replicates : int or None, optional
        The replication budget each contraction rung's own verdict is read at.  ``None``
        reads every rung at every replication it ran.
    return_parts : bool, optional
        Return the unfinished summary and its rate rows rather than the published table.

    Returns
    -------
    pandas.DataFrame or tuple
        The published summary in its published order, or the summary and its rate rows
        when ``return_parts`` is set.

    See Also
    --------
    apply_shared_verdicts : The cells and rate rows every study family shares.
    contraction_verdicts : The per-rung coverage rule this applies.
    contraction_rates : The fitted slopes this appends.
    """
    summary, rates = apply_shared_verdicts(
        _at_verdict_budget(rows, verdict_replicates), record, extra_columns=extra_columns
    )
    contraction_verdicts(summary, record)
    # The full rows, deliberately.  The extra replications were declared for the slope, while
    # each rung's coverage claim keeps its separately declared budget.
    rates.extend(contraction_rates(rows, record, summary.columns, scenarios=scenarios))
    return (summary, rates) if return_parts else finish(summary, rates)


def _rate_row(
    rates: list[dict[str, Any]],
    rows: pd.DataFrame,
    record: StudyRecord,
    columns: Any,
    *,
    label: str,
    cell: str,
    statistic: str,
    suffix: str,
) -> None:
    """One fitted root-n contraction rate, appended as a published row."""
    rates.append(
        fitted_rate_row(
            rows,
            record,
            columns,
            ladder_property="root_n_and_efficiency",
            property_name="root_n_rate",
            cell=cell,
            role="positive",
            statistic=statistic,
            # The label joins the stream only when there is one, so a single-parameter study
            # keeps the seed -- and therefore the published slope -- it already had.
            seed_labels=("root_n_rate", *([label] if label else []), suffix),
            verdict=lambda fitted: (
                fitted.equivalent_to(ROOT_N_SLOPE, ROOT_N_SLOPE_MARGIN)
                and fitted.excludes(EXCLUDED_SLOPE)
            ),
        )
    )


def simultaneous_coverage_verdicts(
    summary: pd.DataFrame,
    *,
    margins: Margins,
    rows: pd.DataFrame | None = None,
    record: StudyRecord | None = None,
    reference_thresholds: Mapping[str, float | None] | None = None,
) -> None:
    """Read each joint-coverage cell against the rule its role answers to.

    The band must hold its exact joint-coverage interval inside the two-sided calibration
    coverage band, the rule every calibrated pointwise cell answers to.  The pointwise
    control must establish joint coverage below the nominal rate.  These separate rules
    neither test a coverage difference nor isolate the effect of the critical value.

    An identity-scale control (role
    ``scale_control``) is the identity band at the band's own critical value: the 99% lower
    bound of the band's paired coverage gain over it must reach
    :data:`~tests.studies.evidence.simultaneous.SCALE_GAIN_FLOOR`, which is what shows the
    band's scale does work.  It needs ``rows`` and ``record``.  A normal-reference control
    (role ``reference_control``) reads :func:`reference_gain_verdict` at the threshold
    ``reference_thresholds`` gives its label.  A cell with the diagnostic role reports its
    interval beside the band and declares no verdict.

    Raises
    ------
    ValueError
        If a scale control is read without ``rows`` and ``record``, or a reference control
        without ``rows``, ``record`` and a threshold entry for its label.
    """
    joint = summary["property"] == SIMULTANEOUS_FAMILY
    for index in summary.index[joint]:
        role = summary.loc[index, "role"]
        if role == DIAGNOSTIC_ROLE:
            summary.loc[index, "passed"] = True
            continue
        if role == SCALE_ROLE:
            if rows is None or record is None:
                raise ValueError("a scale control's verdict reads the rows and the record")
            low, high = scale_gain_interval(rows, record, str(summary.loc[index, "cell"]))
            summary.loc[index, "coverage_gain_ci_lower"] = low
            summary.loc[index, "coverage_gain_ci_upper"] = high
            summary.loc[index, "passed"] = bool(low >= SCALE_GAIN_FLOOR)
            continue
        if role == REFERENCE_ROLE:
            cell = str(summary.loc[index, "cell"])
            label = reference_label(cell)
            if rows is None or record is None or reference_thresholds is None:
                raise ValueError("a reference control's verdict reads the rows and the record")
            if label not in reference_thresholds:
                raise ValueError(f"{cell} has no declared gain clause")
            low, high, passed = reference_gain_verdict(
                rows, record, cell, reference_thresholds[label]
            )
            summary.loc[index, "coverage_gain_ci_lower"] = low
            summary.loc[index, "coverage_gain_ci_upper"] = high
            summary.loc[index, "passed"] = passed
            continue
        coverage = Interval(
            float(summary.loc[index, "coverage_ci_lower"]),
            float(summary.loc[index, "coverage_ci_upper"]),
        )
        if role == "control":
            passed = coverage.high < 1.0 - margins.alpha
        else:
            passed = coverage.within(*margins.calibration_coverage)
        summary.loc[index, "passed"] = bool(passed)


def scale_band_cell(cell: str) -> str:
    """The band cell an identity-scale control cell is paired with."""
    suffix = f"__{SCALE_CONTROL}"
    if not cell.endswith(suffix):
        raise ValueError(f"{cell} is not an identity-scale control cell")
    return f"{cell[: -len(suffix)]}__{SIMULTANEOUS_BAND}"


def scale_gain_seed(record: StudyRecord, cell: str) -> int:
    """The resampling seed of a scale control's gain: ``<label>/scale_gain`` in the family."""
    label = scale_band_cell(cell).rsplit("__", 1)[0]
    return stream_seed(record, SIMULTANEOUS_FAMILY, f"{label}/scale_gain")


def scale_gain_interval(rows: pd.DataFrame, record: StudyRecord, cell: str) -> tuple[float, float]:
    """The paired coverage gain of a band over its identity-scale control ``cell``."""
    family = rows.loc[rows["property"] == SIMULTANEOUS_FAMILY]
    return coverage_gain_interval(
        family.loc[family["cell"] == scale_band_cell(cell)],
        family.loc[family["cell"] == cell],
        replicates=record.margins.bootstrap_replicates,
        confidence_level=record.margins.confidence_level,
        seed=scale_gain_seed(record, cell),
    )


def reference_label(cell: str) -> str:
    """The label of a normal-reference control cell."""
    suffix = f"__{REFERENCE_CONTROL}"
    if not cell.endswith(suffix):
        raise ValueError(f"{cell} is not a normal-reference control cell")
    return cell[: -len(suffix)]


def reference_gain_verdict(
    rows: pd.DataFrame, record: StudyRecord, cell: str, threshold: float | None
) -> tuple[float, float, bool]:
    """The paired gain of a ``t`` band over its normal-reference control, and its verdict.

    The interval is :func:`coverage_gain_interval` on ``<label>/reference_gain``.  With a
    threshold, the clause passes when the 99% lower limit reaches both the threshold and
    :data:`~tests.studies.evidence.simultaneous.SCALE_GAIN_FLOOR` (the nonzero witness: a
    ``t`` band with ``nu = inf`` gains exactly 0 on every replicate and fails).  ``None``
    means the cell carries no gain clause (plan 5.2): the interval is reported and the
    control passes, the cell's own 0.98 ceiling guarding over-coverage.
    """
    label = reference_label(cell)
    family = rows.loc[rows["property"] == SIMULTANEOUS_FAMILY]
    low, high = coverage_gain_interval(
        family.loc[family["cell"] == f"{label}__{T_BAND}"],
        family.loc[family["cell"] == cell],
        replicates=record.margins.bootstrap_replicates,
        confidence_level=record.margins.confidence_level,
        seed=stream_seed(record, SIMULTANEOUS_FAMILY, f"{label}/reference_gain"),
    )
    if threshold is None:
        return low, high, True
    return low, high, bool(low >= max(float(threshold), SCALE_GAIN_FLOOR))


def calibration_controls(
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    labels: Sequence[str],
    efficiency_bounds: Mapping[str, float],
    calibration_n: int,
    shrunken_se_factor: float,
    critical: float,
    positive_suffix: str = "correctly_specified",
) -> pd.DataFrame:
    """The calibration cell's two deliberately invalid arms, derived from its own rows.

    Neither control needs a fit.  ``shrunken_se_control`` multiplies the reported standard
    error by a declared factor below one, so it must fail the SE-ratio band while the estimates
    stay exactly where they were.  ``noise_control`` adds one efficiency-bound unit of
    independent noise to each estimate, so the *empirical* ratio must rise above the band while
    the reported standard errors stay where they were.  Between them the two arms move each
    half of the calibration claim on its own, which is what stops a cell that is right on
    average and wrong replication by replication from passing.

    A pure transformation of ``rows``: it draws no sample and fits nothing, so a study gains
    these arms without spending replications on them.  Shared rather than copied because the
    arithmetic is the same wherever the claim is, and only the declared constants differ.

    ``positive_suffix`` names the arm the controls are derived from.  Most studies call the
    positive arm ``correctly_specified``, but a study whose outcome regression is misspecified
    on purpose must not use that name, because the name would be a false claim.  Such a study
    passes its own suffix here rather than renaming the cell on the way in.

    An empty selection is a refusal, not an empty frame.  A caller whose suffix does not match
    its cells would otherwise derive zero controls in silence, and a study that publishes no
    control reads exactly like a study whose controls all passed.

    The noise is drawn for the whole requested range and indexed by replicate, so a base
    replicate that a recorded failure removed changes no other ``noise_control`` row (RM39
    b2, F2).  ``Generator.normal`` fills its output in order, so with no failure the noise is
    the one a draw sized to the rows gave.  The base rows of each label must hold unique,
    ascending ids inside the requested range.
    """
    source = rows.loc[
        (rows["property"] == "interval_calibration")
        & rows["cell"].str.endswith(f"__{positive_suffix}")
    ]
    scale = {label: efficiency_bounds[label] / np.sqrt(calibration_n) for label in labels}
    controls: list[pd.DataFrame] = []
    for label in labels:
        base = source.loc[source["cell"] == f"{label}__{positive_suffix}"].copy()
        if base.empty:
            raise ValueError(
                f"{label}__{positive_suffix} has no calibration rows to derive controls from"
            )
        shrunken = base.copy()
        shrunken["cell"] = f"{label}__shrunken_se_control"
        shrunken["role"] = "control"
        shrunken["std_error"] *= shrunken_se_factor
        controls.append(_recompute_interval_columns(shrunken, critical))

        noisy = base.copy()
        rng = np.random.default_rng(stream_seed(record, "efficiency_noise", label))
        noisy["cell"] = f"{label}__noise_control"
        noisy["role"] = "control"
        noisy["estimate"] += indexed_noise(rng, base, label, scale=scale[label])
        controls.append(_recompute_interval_columns(noisy, critical))
    return pd.concat(controls, ignore_index=True)


#: The two derived control kinds :func:`calibration_controls` writes beside each positive arm.
CALIBRATION_CONTROL_KINDS = ("shrunken_se_control", "noise_control")


def calibration_derived(
    labels: Sequence[str],
    *,
    positive_suffix: str = "correctly_specified",
    kinds: Sequence[str] = CALIBRATION_CONTROL_KINDS,
) -> dict[str, tuple[str, ...]]:
    """Each calibration positive arm's derived controls, as ``property/cell`` names.

    The declaration a module with :func:`calibration_controls` publishes as ``DERIVED_CELLS``
    and hands to ``fit_properties(derived=...)``.  A replicate that the positive arm lost is
    also lost to its controls, so a record of that fit names all of them.

    Parameters
    ----------
    labels : Sequence of str
        The calibration labels, as :func:`calibration_controls` takes them.
    positive_suffix : str
        The positive arm's cell suffix.
    kinds : Sequence of str
        The control suffixes the module derives.

    Returns
    -------
    dict
        Each positive ``interval_calibration/<label>__<suffix>`` cell to its controls.
    """
    return {
        f"interval_calibration/{label}__{positive_suffix}": tuple(
            f"interval_calibration/{label}__{kind}" for kind in kinds
        )
        for label in labels
    }


def indexed_noise(
    rng: np.random.Generator, base: pd.DataFrame, label: str, *, scale: float
) -> np.ndarray:
    """Normal noise for each base row, drawn over the requested range and indexed by replicate.

    A base replicate that a recorded failure removed changes no other row's noise (RM39 b2,
    F2; rev 3 G9).  ``Generator.normal`` fills its output in order, so with no failure the
    noise equals a draw sized to the rows.

    Parameters
    ----------
    rng : numpy.random.Generator
        The label's noise stream.
    base : pandas.DataFrame
        The positive arm's rows, with unique ascending replicate ids.
    label : str
        The label, for the error message.
    scale : float
        The noise's standard deviation.

    Returns
    -------
    numpy.ndarray
        One noise value per base row, in the rows' order.
    """
    noise = rng.normal(scale=scale, size=_noise_size(base, label))
    return noise[base["replicate"].to_numpy().astype(np.int64)]


def _noise_size(base: pd.DataFrame, label: str) -> int:
    """The requested range a label's noise is drawn over, after checking its replicate ids."""
    requested = base["requested_replicates"].unique()
    if len(requested) != 1:
        raise ValueError(f"{label} has inconsistent requested replication counts")
    size = int(requested[0])
    ids = base["replicate"].to_numpy()
    if (
        len(ids) == 0
        or np.any(np.diff(ids) <= 0)
        or int(ids[0]) < 0
        or int(ids[-1]) >= size
        or not np.all(ids == np.round(ids))
    ):
        raise ValueError(
            f"{label} calibration rows need unique, ascending replicate ids inside "
            f"0..{size - 1} to index the noise by replicate"
        )
    return size


def _recompute_interval_columns(rows: pd.DataFrame, critical: float) -> pd.DataFrame:
    """Rebuild ``covered`` and ``rejected`` after a mutation moved an estimate or an SE."""
    half = critical * rows["std_error"]
    rows["covered"] = (
        (rows["estimate"] - half <= rows["truth"]) & (rows["truth"] <= rows["estimate"] + half)
    ).astype(int)
    rows["rejected"] = (np.abs(rows["estimate"] / rows["std_error"]) > critical).astype(int)
    if "withheld" in rows:
        rows.loc[rows["withheld"] == 1, ["covered", "rejected"]] = 0
    return rows


#: The side of the calibration band that each standard-error control must leave.  A
#: control's reported standard error is wrong in a known direction: ``shrunken_se_control``
#: multiplies it by a factor below one, so its SE-ratio interval must fall below the band;
#: ``inflated_se_control`` reads a curve that is known to be too wide, so its interval must
#: rise above the band.  The two kinds differ only in this side, and
#: :func:`se_ratio_leaves_band` is the one rule both read.
SE_CONTROL_SIDES: dict[str, Literal["below", "above"]] = {
    "shrunken_se_control": "below",
    "inflated_se_control": "above",
    # X40 law Q: the curve without the tuning term, and the fold-average rows scored on the
    # population target.  Both report an SE below the spread they claim to describe.
    "term_dropped_control": "below",
    "population_truth_control": "below",
    # X75 S1 (mtp-tuning-extensions): a tuned cap at a dose with atoms read with node 2's term
    # over the off-atom weight or without its atom term (both below), and a quantile on an atom
    # read with the continuity form of its influence (above).
    "atom_normalisation_control": "below",
    "atom_term_dropped_control": "below",
    "continuity_form_control": "above",
    # X11 PR A: a clustered learned-rule fit read with the row-level SE that ignores the clusters.
    "row_variance_control": "below",
    # X11 PR B: a learned-rule fit of R splits read with the mean single-split SE over
    # sqrt(R), which treats the splits as independent samples although they share every row.
    "independent_splits_control": "below",
    # X11 PR E1 (X28): a fold-evaluated stratum curve without its fold-share normalisation, and
    # a marginal curve without its share term. Both report an SE below the spread.
    "unnormalised_curve_control": "below",
    "share_dropped_control": "below",
    # X11 PR F2: an interpolating learner fitted in sample, where condition C5a fails, read
    # with its own curve's SE against the value of its own rule.
    "interpolating_control": "below",
    # A2 (CDR-001): the A1-era tilt interval, the MAR standard error centred on the untargeted
    # tilted plug-in.  The tilted parameter's own influence curve is wider than the MAR one on
    # the declared law, so the MAR SE understates the plug-in's spread.
    "mar_variance_control": "below",
    # X239 (composite-tmle-targets): the plug-in of the true outcome regression before targeting,
    # read with the targeted fit's SE.  The plug-in varies only with the sample of the covariates,
    # so the SE exceeds its spread.
    "untargeted_control": "above",
}

#: The calibration controls whose deliberately invalid interval misses the truth while its
#: standard error stays honest, so their coverage interval must lie wholly below the band floor,
#: each with the name of its accounting clause.  X82 SH: a bound at a smaller ``Gamma`` read
#: against the declared bound's truth.  X11 PR C: a learned rule fitted on the validation rows
#: that then evaluate it, whose estimate is optimistic for its own value.  X75 S2: a tuned
#: stratum row scored on the stratum's mean under the pooled tuner's cap, and a missing-outcome
#: row scored on the mean under the respondents' tuner's cap, each a fixed bias.
COVERAGE_CONTROLS: dict[str, str] = {
    "wrong_gamma_control": "wrong-gamma coverage below band",
    "validation_rule_control": "validation-rule coverage below band",
    "pooled_tuner_truth_control": "pooled-tuner-truth coverage below band",
    "respondent_truth_control": "respondent-truth coverage below band",
    # X94 S-c (deep-ltmle-crossfit): the joint path's seam broken on purpose, the observed
    # pass stitched as the regimen pass's initial (X1) or node t + 1's head read at node t (X2),
    # on the wrong-g arm M and on the declared arm K (XK1, XK2).
    "observed_pass_control": "observed-pass coverage below band",
    "shifted_read_control": "shifted-read coverage below band",
    "observed_pass_k_control": "observed-pass coverage on K below band",
    "shifted_read_k_control": "shifted-read coverage on K below band",
}


def _se_control_clause(control: str, side: Literal["below", "above"]) -> str:
    # The two generic controls keep the short names that clause-bindings.csv binds; a
    # study-specific control names itself, because a family rule names each clause once.
    if control in ("shrunken_se_control", "inflated_se_control"):
        return f"se ratio {side} band"
    return f"{control.removesuffix('_control').replace('_', ' ')} se ratio {side} band"


def se_ratio_leaves_band(
    ratio: Interval, band: tuple[float, float], side: Literal["below", "above"]
) -> bool:
    """Whether an SE-ratio interval lies wholly outside ``band`` on ``side``.

    The rule of every standard-error control, and of a noise control that has no efficiency
    band to read.  A control passes only when the whole interval clears the band, so a study
    too small to resolve the direction cannot pass it.
    """
    if side == "below":
        return bool(ratio.high < band[0])
    if side == "above":
        return bool(ratio.low > band[1])
    raise ValueError(f"unknown side {side!r}; expected 'below' or 'above'")


def ratio_columns(
    summary: pd.DataFrame,
    group: pd.DataFrame,
    record: StudyRecord,
    family: str,
    cell: str,
    efficiency_bounds: Mapping[str, float] | None,
) -> Interval:
    """Write one cell's SE-ratio interval, and its efficiency columns when it has a bound.

    The intervals of :func:`~tests.studies.evidence.properties.ratio_intervals`, on the stream
    ``(family, cell)``.  ``group`` is the cell's rows, from one :func:`cell_groups` of the
    family, so a caller that reads every cell groups the rows once.  The bound is keyed by the
    cell's stem, before its first ``__``.

    Returns
    -------
    Interval
        The cell's SE-ratio interval.
    """
    margins = record.margins
    varies = record.truth_varies_by_replicate
    bound = None if efficiency_bounds is None else efficiency_bounds[cell.split("__", 1)[0]]
    intervals = ratio_intervals(
        group,
        replicates=margins.bootstrap_replicates,
        confidence_level=margins.confidence_level,
        seed=stream_seed(record, family, cell),
        bound=bound,
        truth_varies=varies,
    )
    ratio = intervals["se_ratio"]
    mask = (summary["property"] == family) & (summary["cell"] == cell)
    summary.loc[mask, "se_ratio_ci_lower"] = ratio.low
    summary.loc[mask, "se_ratio_ci_upper"] = ratio.high
    if bound is not None:
        scale = float(np.sqrt(int(group["n"].iloc[0]))) / bound
        spread = (
            float(np.std(spread_values(group, truth_varies=True), ddof=1))
            if varies
            else float(group["estimate"].std(ddof=1))
        )
        for kind, point in (
            ("empirical", spread * scale),
            ("reported", float(group["std_error"].mean() * scale)),
        ):
            interval = intervals[f"efficiency_{kind}"]
            summary.loc[mask, f"efficiency_{kind}_ratio"] = point
            summary.loc[mask, f"efficiency_{kind}_ci_lower"] = interval.low
            summary.loc[mask, f"efficiency_{kind}_ci_upper"] = interval.high
    return ratio


#: The readings of a calibration row, in the order :func:`calibration_reading` tries them.
CALIBRATION_READINGS = ("calibrated", "conservative", "finite_sample", "defect_suspect")


def calibration_reading(
    ratio: Interval,
    coverage: Interval,
    *,
    se_band: tuple[float, float],
    coverage_band: tuple[float, float],
    nominal: float,
) -> str:
    """Read a calibration row from its SE-ratio and coverage intervals.

    In order: ``calibrated`` when both intervals lie inside their bands; ``conservative`` when
    the SE-ratio interval lies wholly above 1 with its lower end at or below the band's upper
    end, and the coverage interval's lower end is at or above the band's lower end (an SE too
    large by up to about the band's width, whose interval covers at least the floor);
    ``finite_sample`` when the SE-ratio interval contains 1 and the coverage interval reaches
    ``nominal``, which is a finite-sample red only if its diagnosis finds no defect; and
    otherwise ``defect_suspect``.

    Parameters
    ----------
    ratio, coverage : Interval
        The row's SE-ratio and exact coverage intervals.
    se_band, coverage_band : tuple of float
        The calibration bands.
    nominal : float
        The intervals' nominal coverage.

    Returns
    -------
    str
        One of :data:`CALIBRATION_READINGS`.
    """
    if ratio.within(*se_band) and coverage.within(*coverage_band):
        return "calibrated"
    if 1.0 < ratio.low <= se_band[1] and coverage.low >= coverage_band[0]:
        return "conservative"
    if ratio.low <= 1.0 <= ratio.high and coverage.high >= nominal:
        return "finite_sample"
    return "defect_suspect"


def calibration_reading_verdicts(
    summary: pd.DataFrame,
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    positive_suffix: str,
    families: Sequence[str],
    efficiency_bounds: Mapping[str, float] | None = None,
) -> None:
    """Write the gated rows' ``calibration_reading``, and the reading families' SE ratios.

    A gated row is an ``interval_calibration`` row whose cell ends in ``positive_suffix``; its
    verdict stays the band rule's, and the reading says which of
    :data:`CALIBRATION_READINGS` a red row is.  The coverage interval is read at both extreme
    splits of the row's lost draws (none of them covered, and all), and the row publishes the
    later of the two readings in :data:`CALIBRATION_READINGS` order, so a loss can never move a
    row to a more convenient reading.  Each row of ``families`` gets its SE-ratio interval
    (:func:`ratio_columns`), which :func:`apply_shared_verdicts` writes only for the calibration
    family; it has no colour, so its reading stays missing (``NaN``, as the committed table
    reads it back), as on every other row.  The reading families are published by
    :func:`reported_verdicts`.
    """
    margins = record.margins
    if "calibration_reading" not in summary.columns:
        summary["calibration_reading"] = pd.Series(
            [np.nan] * len(summary), dtype=object, index=summary.index
        )
    else:
        summary["calibration_reading"] = summary["calibration_reading"].astype(object)
    for family in families:
        groups = cell_groups(rows, family)
        for index in summary.index[summary["property"] == family]:
            cell = str(summary.loc[index, "cell"])
            ratio_columns(summary, groups[cell], record, family, cell, efficiency_bounds)
    gated = (summary["property"] == "interval_calibration") & summary["cell"].astype(
        str
    ).str.endswith(f"__{positive_suffix}")
    for index in summary.index[gated]:
        summary.at[index, "calibration_reading"] = least_favourable_reading(
            summary_interval(summary, index, "se_ratio"),
            survivors=int(summary.loc[index, "replicates"]),
            covered=round(
                float(summary.loc[index, "coverage"]) * int(summary.loc[index, "replicates"])
            ),
            lost=int(summary.loc[index, "failed_replicates"]),
            margins=margins,
        )


def least_favourable_reading(
    ratio: Interval, *, survivors: int, covered: int, lost: int, margins: Margins
) -> str:
    """The later reading of a gated row over the two extreme splits of its lost draws.

    The reading is not monotone in the covered count: as coverage rises, a row whose SE-ratio
    interval is inside its band reads defect suspect, then calibrated, then finite-sample or
    conservative.  But each reading's region is an interval of the count (conservative and
    finite-sample are closed upward, calibrated is a middle interval), so the largest
    :data:`CALIBRATION_READINGS` index over the splits falls at one end, and the two extremes
    bound every split.

    Parameters
    ----------
    ratio : Interval
        The row's SE-ratio interval.
    survivors, covered, lost : int
        The surviving draws, how many of them covered, and the lost draws.
    margins : Margins
        The study's margins.

    Returns
    -------
    str
        One of :data:`CALIBRATION_READINGS`.
    """
    readings = [
        calibration_reading(
            ratio,
            clopper_pearson(
                covered + j, survivors + lost, confidence_level=margins.confidence_level
            ),
            se_band=margins.calibration_se_ratio,
            coverage_band=margins.calibration_coverage,
            nominal=1.0 - margins.alpha,
        )
        for j in sorted({0, lost})
    ]
    return max(readings, key=CALIBRATION_READINGS.index)


def calibration_verdicts(
    summary: pd.DataFrame,
    *,
    margins: Margins,
    efficiency_band: tuple[float, float] | None = None,
    positive_suffix: str | Sequence[str] = "correctly_specified",
) -> None:
    """Read each calibration cell's verdict against the rule its *kind* answers to.

    :func:`apply_shared_verdicts` writes the one-kind rule, which is right for a study whose
    calibration cell has no controls.  A study that declares the two arms above has three kinds
    held to three different rules, and each row must publish the verdict of its own kind rather
    than the positive arm's.  Written here rather than per study for the reason the arms are:
    the rules belong to the instrument, and only the band belongs to the study that can compute
    an exact bound at all.

    A standard-error control of either direction reads :data:`SE_CONTROL_SIDES`.  A study
    whose invalid arm reports too large a standard error, such as the omitted-variable bound
    read without its share term, declares an ``inflated_se_control`` cell and computes that
    arm's rows itself; :func:`calibration_controls` derives only the shrunken arm.

    ``efficiency_band`` is optional, because a study may use an exact bound only to size the
    noise arm without claiming that its estimator attains the bound.  Such a study publishes no
    efficiency columns at all, so the intervals are read lazily and only where a band exists.

    Without a band the noise arm answers to the SE-ratio rule.  Added noise inflates the
    empirical spread while the reported standard errors stay where they were, so the ratio
    falls below its band.  That is the same movement the efficiency rule reads, and it is the
    only reading left when there is no bound to form an efficiency ratio against.

    ``positive_suffix`` names the positive arm, for the reason
    :func:`calibration_controls` takes it.  A study whose positives carry more than one name,
    because some of its cells are not correctly specified, passes them all.

    A :data:`DIAGNOSTIC_ROLE` row publishes its intervals and states no verdict, as the
    coverage and joint-coverage readers treat it.
    """
    positives = (positive_suffix,) if isinstance(positive_suffix, str) else tuple(positive_suffix)
    calibration = summary["property"] == "interval_calibration"
    for index in summary.index[calibration]:
        if "role" in summary.columns and summary.loc[index, "role"] == DIAGNOSTIC_ROLE:
            summary.loc[index, "passed"] = True
            continue
        kind = str(summary.loc[index, "cell"]).rsplit("__", 1)[-1]
        ratio = summary_interval(summary, index, "se_ratio")
        if kind in positives:
            coverage = summary_interval(summary, index, "coverage")
            passed = ratio.within(*margins.calibration_se_ratio) and coverage.within(
                *margins.calibration_coverage
            )
            if efficiency_band is not None:
                passed = (
                    passed
                    and summary_interval(summary, index, "efficiency_empirical").within(
                        *efficiency_band
                    )
                    and summary_interval(summary, index, "efficiency_reported").within(
                        *efficiency_band
                    )
                )
        elif kind in SE_CONTROL_SIDES:
            passed = se_ratio_leaves_band(
                ratio, margins.calibration_se_ratio, SE_CONTROL_SIDES[kind]
            )
        elif kind in COVERAGE_CONTROLS:
            # An interval that misses the truth with an honest spread: the estimate of a bound
            # at a smaller sensitivity parameter read against the declared bound's truth, or an
            # optimistic learned-rule estimate.  The study must see that it misses.
            coverage = summary_interval(summary, index, "coverage")
            passed = coverage.high < margins.calibration_coverage[0]
        elif kind == "noise_control":
            passed = (
                summary_interval(summary, index, "efficiency_empirical").low > efficiency_band[1]
                if efficiency_band is not None
                else se_ratio_leaves_band(ratio, margins.calibration_se_ratio, "below")
            )
        else:
            raise ValueError(f"unknown calibration cell kind {kind!r}")
        summary.loc[index, "passed"] = bool(passed)


def coverage_witness_verdicts(summary: pd.DataFrame, *, family: str, margins: Margins) -> None:
    """A two-arm coverage witness: the shipped arm inside the band, the mutation arm not.

    A witness family pairs a shipped estimator with a deliberate mutation of one step, both
    read on the same draws and fits.  The ``positive`` row (the shipped arm) passes when its
    exact coverage interval lies inside ``margins.calibration_coverage``; the ``control`` row
    (the mutation arm) passes when its interval does not and its coverage is below the shipped
    arm's, so an arm that over-covers is not read as the mutation's failure.  The family's
    joint verdict needs both rows.

    It is not a :data:`COVERAGE_CONTROLS` entry.  Those controls are directional: the interval
    must lie wholly below the band floor, so a study too small to resolve the direction cannot
    pass them, and an arm whose coverage sits just under the floor (0.91 against 0.92, say)
    clears it with low probability at any affordable R.  The reading "not inside the band" is
    sound only when the same draws also put the shipped arm inside it, which shows the study
    resolves the band; so the two rows form one claim, never a control on its own.

    Parameters
    ----------
    summary : pandas.DataFrame
        The cell summary, which this writes ``passed`` and ``property_passed`` on.
    family : str
        The witness property.
    margins : Margins
        The study's margins, for the calibration coverage band.
    """
    mask = summary["property"] == family
    if not mask.any():
        return
    low, high = margins.calibration_coverage
    roles = set(summary.loc[mask, "role"])
    if roles != {"positive", "control"}:
        raise ValueError(f"{family} needs one positive and one control arm; got {sorted(roles)}")
    shipped = float(summary.loc[mask & (summary["role"] == "positive"), "coverage"].iloc[0])
    for index in summary.index[mask]:
        inside = summary_interval(summary, index, "coverage").within(low, high)
        positive = summary.loc[index, "role"] == "positive"
        below = float(summary.loc[index, "coverage"]) < shipped
        summary.loc[index, "passed"] = bool(inside if positive else not inside and below)
    summary.loc[mask, "property_passed"] = bool(summary.loc[mask, "passed"].all())


def coverage_witness_rule(family: str) -> pf.FamilyRule:
    """The rule of :func:`coverage_witness_verdicts` for ``family``.

    Parameters
    ----------
    family : str
        The witness property.

    Returns
    -------
    FamilyRule
        One S2 clause per arm, sharing the pair's joint verdict, and the control's clause that
        its coverage lies below the shipped arm's.
    """

    def band(ctx: pf.Context) -> tuple[float, float]:
        return ctx.margins.calibration_coverage

    def not_inside(ctx: pf.Context, row: pd.Series, iv: Interval) -> pf.Judged:
        low, high = band(ctx)
        return pf.Judged(max(low - iv.low, iv.high - high), not iv.within(low, high))

    def shipped_row(ctx: pf.Context) -> pd.Series:
        summary = ctx.summary
        mask = (summary["property"] == family) & (summary["role"] == "positive")
        return summary.loc[mask].iloc[0]

    def shipped_cell(ctx: pf.Context, row: pd.Series) -> list[tuple[str, str]]:
        return [(family, str(shipped_row(ctx)["cell"]))]

    def compare(ctx: pf.Context, coverage: float) -> pf.Judged:
        shipped = float(shipped_row(ctx)["coverage"])
        return pf.Judged(shipped - coverage, bool(coverage < shipped))

    def below_shipped(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return compare(ctx, float(row["coverage"]))

    def below_candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        # Each split of the control's lost replicates, against each split of the shipped arm's.
        # The comparison is monotone in the shipped arm's split, so its two extremes suffice.
        survivors = int(row["replicates"])
        hits = round(float(row["coverage"]) * survivors)
        k = ctx.k(row)
        reference = shipped_row(ctx)
        shipped_survivors = int(reference["replicates"])
        shipped_hits = round(float(reference["coverage"]) * shipped_survivors)
        shipped_k = ctx.k(reference)
        out = []
        for i in sorted({0, shipped_k}):
            shipped = (shipped_hits + i) / (shipped_survivors + shipped_k)
            suffix = f"; shipped i={i} covered" if shipped_k else ""
            for j in range(k + 1):
                coverage = (hits + j) / (survivors + k)
                out.append(
                    (
                        f"j={j} covered{suffix}",
                        pf.Judged(shipped - coverage, bool(coverage < shipped)),
                    )
                )
        return out

    return pf.FamilyRule(
        families=frozenset({family}),
        shared="coverage_witness_verdicts",
        clauses=(
            pf.proportion_clause(
                "shipped coverage in calibration band",
                statistic="S2",
                judge=pf.band_judge(band),
                applies=pf.roles("positive"),
            ),
            pf.proportion_clause(
                "mutation coverage not in calibration band",
                statistic="S2",
                judge=not_inside,
                applies=pf.roles("control"),
            ),
            pf.Clause(
                "mutation coverage below shipped coverage",
                "S2",
                pf.roles("control"),
                below_shipped,
                below_candidates,
                imputation=pf.SUPPORT,
                reads=shipped_cell,
            ),
        ),
        group="pair",
    )


@dataclass(frozen=True)
class Necessity:
    """One study's declaration of a necessity family: the verdict and its rule read it.

    The module states each necessity family once, as a module constant, and passes the same
    object to :func:`necessity_verdicts` (or :func:`alternative_target_necessity_verdicts`) and
    to :func:`necessity_rule`.  The failure accounting therefore reads the labels, arms,
    column and threshold the verdict read (rev 3 D3'd).

    Parameters
    ----------
    family : str
        The property the cells are filed under.
    labels : tuple of str
        The parameters the family reports.  Cell names are ``f"{label}__{arm}"``.
    arms : tuple of str
        The positive and control suffixes, in that order.
    column : str
        The summary column the joint displacement is published in.
    threshold : float
        The declared minimum displacement, in positive-arm empirical standard deviations.
    truth_varies : bool
        :attr:`StudyRecord.truth_varies_by_replicate`.  Given it, the displacement reads each
        arm's error, each arm subtracting its own truth.
    alternative_truths : Mapping or None
        The exact control target of each label, for a control that estimates a different valid
        parameter; ``None`` for an ordinary necessity family.
    """

    family: str
    labels: tuple[str, ...]
    arms: tuple[str, str]
    column: str
    threshold: float
    truth_varies: bool = False
    alternative_truths: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "labels", tuple(self.labels))
        object.__setattr__(self, "arms", tuple(self.arms))
        if len(self.arms) != 2:
            raise ValueError(f"{self.family} declares {len(self.arms)} arms, not two")
        if not self.labels:
            raise ValueError(f"{self.family} declares no label")
        if self.alternative_truths is not None:
            missing = sorted(set(self.labels) - set(self.alternative_truths))
            if missing:
                raise ValueError(f"{self.family} has no alternative truth for {missing}")
            if self.truth_varies:
                raise ValueError(
                    f"{self.family} reads one alternative truth per label, and declares a "
                    "truth that varies by replication"
                )

    def label_of(self, cell: str) -> str:
        """The label of one of the family's cells."""
        for label in self.labels:
            for arm in self.arms:
                if cell == f"{label}__{arm}":
                    return label
        raise ValueError(f"{cell} is not a cell of {self.family}")


def _displacement_verdicts(summary: pd.DataFrame, rows: pd.DataFrame, necessity: Necessity) -> None:
    mask = summary["property"] == necessity.family
    if not mask.any():
        return
    positive_arm, control_arm = necessity.arms
    positive = mask & (summary["role"] == "positive")
    control = mask & (summary["role"] == "control")
    summary.loc[positive, "passed"] = summary.loc[positive, "bias_equivalent"]
    summary.loc[control, "passed"] = summary.loc[control, "bias_discriminated"]

    displacement = min(
        paired_displacement(
            rows,
            necessity.family,
            f"{label}__{positive_arm}",
            f"{label}__{control_arm}",
            truth_varies=necessity.truth_varies,
        )
        for label in necessity.labels
    )
    summary.loc[mask, necessity.column] = displacement
    summary.loc[mask, "property_passed"] = bool(
        summary.loc[mask, "passed"].all() and displacement >= necessity.threshold
    )


def necessity_verdicts(summary: pd.DataFrame, rows: pd.DataFrame, necessity: Necessity) -> None:
    """Was the step load bearing, and did it carry the estimate the right way?

    A *necessity* family pairs a positive arm against a control that removes exactly one step
    -- the fluctuation, the backward recursion, the declared projection measure -- and leaves
    everything else, including the draw, alone.  Two claims come out of that, and the family
    needs both.  Each row's own endpoint says the positive arm's bias is inside the
    equivalence margin and the control's is outside it.  But a step that did nothing at all
    would satisfy *neither* arm's rule in a way that distinguishes it, because the control
    would then simply be the estimate.  So the pair needs a statement of its own, and it is
    the displacement: how far the control's mean sits from the positive arm's, in that arm's
    empirical spread, against a threshold the study declared before the run.

    Where a family reports more than one label, the published figure is the *least* displaced
    pair rather than the average.  The claim is that the step matters for every parameter the
    family reports, and an average lets a well-displaced label carry an inert one.

    Written here rather than per study for the reason
    :func:`crossfit_overfitting_verdicts` is: a rule written in each study is a rule that can be
    changed in one of them.  The study supplies only its :class:`Necessity` declaration, which
    :func:`necessity_rule` reads as well.

    Parameters
    ----------
    summary : pandas.DataFrame
        The cell summary, which this writes ``passed``, the declared column and
        ``property_passed`` on.
    rows : pandas.DataFrame
        The replication rows both arms were emitted from, paired on ``replicate``.
    necessity : Necessity
        The family's declaration.

    Raises
    ------
    ValueError
        When the declaration names alternative truths, which
        :func:`alternative_target_necessity_verdicts` reads.
    """
    if necessity.alternative_truths is not None:
        raise ValueError(
            f"{necessity.family} declares alternative truths; "
            "alternative_target_necessity_verdicts reads them"
        )
    _displacement_verdicts(summary, rows, necessity)


def alternative_target_necessity_verdicts(
    summary: pd.DataFrame,
    rows: pd.DataFrame,
    record: StudyRecord,
    necessity: Necessity,
) -> None:
    """Require a declared analysis choice to select between two exact targets.

    Some necessity controls estimate a different valid parameter. An omitted observation
    weight, for example, targets the selected population instead of producing an arbitrary
    wrong number. A population-target bias check proves the omission matters. It does not
    prove the control converges to the alternative target that explains the failure.

    This helper adds that second direction to :func:`necessity_verdicts`, and it *calls* the
    same displacement rule rather than restating it.  What is added here is the second
    direction alone, ANDed into the verdicts the shared rule wrote.

    Three claims therefore hold together.  The positive arm must recover the study truth.
    The control must miss that truth and recover its declared alternative truth.  The paired
    displacement must clear the study's threshold.  A control that misses its claimed
    alternative target fails both its own displayed row and the joint property.

    Parameters
    ----------
    summary : pandas.DataFrame
        The cell summary, which this function updates with both target verdicts.
    rows : pandas.DataFrame
        Paired replication rows for the positive and control arms.
    record : StudyRecord
        Supplies the standardized-bias margin and confidence level.
    necessity : Necessity
        The family's declaration, with its alternative truths.

    Raises
    ------
    ValueError
        When the declaration names no alternative truth, or the study's truth varies by
        replication.
    """
    family = necessity.family
    mask = summary["property"] == family
    if not mask.any():
        return
    if necessity.alternative_truths is None:
        raise ValueError(f"{family} declares no alternative truth")
    if necessity.column not in summary:
        summary[necessity.column] = np.nan

    _displacement_verdicts(summary, rows, necessity)

    control_arm = necessity.arms[1]
    alternative_passed = alternative_target_verdicts(
        summary,
        rows,
        record,
        family=family,
        alternative_truths={
            f"{label}__{control_arm}": float(necessity.alternative_truths[label])
            for label in necessity.labels
        },
    )

    # ANDed into what the shared rule already decided, rather than recomputed beside it.
    # ``_displacement_verdicts`` has written the displacement clause and every row's own bias
    # verdict; the only claim it cannot make is that the control reaches the target this
    # study declares for it.
    summary.loc[mask, "property_passed"] = bool(
        summary.loc[mask, "property_passed"].all() and all(alternative_passed)
    )


def alternative_target_verdicts(
    summary: pd.DataFrame,
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    family: str,
    alternative_truths: Mapping[str, float],
) -> list[bool]:
    """Require each named control cell to recover the alternative target it claims.

    The second direction of :func:`alternative_target_necessity_verdicts`, written once for
    every family whose control reads an exact limit, including a family with no paired
    displacement.  A double-robustness ``both_wrong`` cell is one: its fit converges to a
    declared limit that differs from the truth, and a bias check around the truth alone
    cannot tell that limit from an arbitrary wrong number.

    For each cell the control's errors around ``alternative_truths[cell]`` go through the
    same standardized-bias interval the positive arms answer to, scaled by that control's own
    spread.  The four ``alternative_*`` columns record the interval, and the cell's ``passed``
    is ANDed with the verdict.  The row's own bias endpoint is not recomputed.  ``property_passed``
    is untouched: :func:`alternative_target_necessity_verdicts` ANDs the returned verdicts into
    its joint clause, and :func:`finish` defaults any other family's to ``passed``.

    Parameters
    ----------
    summary : pandas.DataFrame
        The cell summary, which this function updates with the target verdicts.
    rows : pandas.DataFrame
        Replication rows of the control cells.
    record : StudyRecord
        Supplies the standardized-bias margin and confidence level.
    family : str
        The property family that owns the cells.
    alternative_truths : Mapping[str, float]
        Exact control target for each cell name.

    Returns
    -------
    list of bool
        Whether each control recovered its target, in the order of ``alternative_truths``.
    """
    mask = summary["property"] == family
    if not mask.any():
        return []
    if record.truth_varies_by_replicate:
        raise ValueError(
            f"{family} reads one alternative truth per cell, and {record.slug} declares a "
            "truth that varies by replication"
        )

    numeric = (
        "alternative_truth",
        "alternative_bias_ci_lower",
        "alternative_bias_ci_upper",
        "alternative_bias_margin",
    )
    for name in numeric:
        if name not in summary:
            summary[name] = np.nan
    if "alternative_bias_equivalent" not in summary:
        # ``NaN`` rather than ``None``: the published CSV reads an empty cell back as ``NaN``,
        # and the recomputation gate compares the two.
        summary["alternative_bias_equivalent"] = pd.Series(
            [np.nan] * len(summary), dtype=object, index=summary.index
        )
    else:
        summary["alternative_bias_equivalent"] = summary["alternative_bias_equivalent"].astype(
            object
        )

    recovered: list[bool] = []
    for control_cell, alternative in alternative_truths.items():
        group = rows.loc[(rows["property"] == family) & (rows["cell"] == control_cell)]
        if group.empty:
            raise ValueError(f"{family} has no rows for {control_cell}")
        truth = float(alternative)
        verdict = standardized_bias_verdict(
            group["estimate"].to_numpy(dtype=float) - truth,
            margin=record.margins.standardized_bias,
            confidence_level=record.margins.confidence_level,
        )
        cell_mask = mask & (summary["cell"] == control_cell)
        if int(cell_mask.sum()) != 1:
            raise ValueError(f"{family} has {int(cell_mask.sum())} summary rows for {control_cell}")
        summary.loc[cell_mask, "alternative_truth"] = truth
        summary.loc[cell_mask, "alternative_bias_ci_lower"] = verdict.interval.low
        summary.loc[cell_mask, "alternative_bias_ci_upper"] = verdict.interval.high
        summary.loc[cell_mask, "alternative_bias_margin"] = verdict.margin
        summary.loc[cell_mask, "alternative_bias_equivalent"] = verdict.equivalent
        summary.loc[cell_mask, "passed"] = bool(
            summary.loc[cell_mask, "passed"].iloc[0] and verdict.equivalent
        )
        recovered.append(bool(verdict.equivalent))
    return recovered


def _paired_cell_verdicts(
    summary: pd.DataFrame,
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    family: str,
    positive_cell: str,
    control_cell: str,
    positive_rule: Callable[[Interval, Interval, Margins], bool],
    control_ceiling: float,
    gain_floor: float,
) -> None:
    """One positive cell, one deliberately wrong control, and the gain the pair buys.

    Three statements, and they do not all belong to the same row.  The positive arm claims a
    standard error its own family calls honest.  The control claims the opposite, that a
    deliberately wrong variance understates it by a wide margin.  The third is about the
    *pair*: the positive arm has to buy coverage the control does not have, on the same
    draws, which is why the two arms share a seed.

    Each row therefore publishes its own verdict in ``passed`` and the paired clause in
    ``property_passed``.  One scalar broadcast across the property published the positive
    arm's rule beside a control whose SE ratio was 0.58 and whose coverage was 0.65, so a
    reader could not tell which statement the "Pass" belonged to.

    Only ``positive_rule`` differs between the families that call this.  Everything else --
    the two resampled SE ratios, the paired coverage interval, the control's ceiling and the
    six published columns -- is one statement written once, for the reason
    :func:`~tests.studies.evidence.properties.coverage_gain_interval` is: a statistic
    written twice is a statistic that can be changed once.

    Parameters
    ----------
    summary : pandas.DataFrame
        The cell summary, which this writes the two intervals, ``passed`` and
        ``property_passed`` on.
    rows : pandas.DataFrame
        The replication rows both arms were emitted from, paired on ``replicate``.
    record : StudyRecord
        Supplies the margins and the resampling streams.
    family : str
        The property the two cells are filed under.
    positive_cell : str
        The cell the positive arm publishes under.
    control_cell : str
        The cell the control arm publishes under.
    positive_rule : Callable[[Interval, Interval, Margins], bool]
        The positive arm's own rule, read off its resampled SE ratio, its exact coverage
        interval and the study's margins.
    control_ceiling : float
        What the control's SE ratio must fall below.
    gain_floor : float
        The coverage the positive arm must buy over the control.
    """
    margins = record.margins
    selected = rows.loc[rows["property"] == family]
    positive = selected.loc[selected["cell"] == positive_cell]
    control = selected.loc[selected["cell"] == control_cell]
    positive_se = se_ratio_interval(
        positive,
        replicates=margins.bootstrap_replicates,
        confidence_level=margins.confidence_level,
        seed=stream_seed(record, family, positive_cell),
        truth_varies=record.truth_varies_by_replicate,
    )
    control_se = se_ratio_interval(
        control,
        replicates=margins.bootstrap_replicates,
        confidence_level=margins.confidence_level,
        seed=stream_seed(record, family, control_cell),
        truth_varies=record.truth_varies_by_replicate,
    )
    gain = coverage_gain_interval(
        positive,
        control,
        replicates=margins.bootstrap_replicates,
        confidence_level=margins.confidence_level,
        seed=stream_seed(record, family, "coverage_gain"),
    )
    positive_mask = (summary["property"] == family) & (summary["cell"] == positive_cell)
    coverage = summary_interval(summary, summary.index[positive_mask.to_numpy()][0], "coverage")
    verdicts = {
        positive_cell: bool(positive_rule(positive_se, coverage, margins)),
        control_cell: bool(control_se.high <= control_ceiling),
    }
    joint = bool(all(verdicts.values()) and gain[0] >= gain_floor)
    for cell, interval in ((positive_cell, positive_se), (control_cell, control_se)):
        mask = (summary["property"] == family) & (summary["cell"] == cell)
        summary.loc[mask, "se_ratio_ci_lower"] = interval.low
        summary.loc[mask, "se_ratio_ci_upper"] = interval.high
        summary.loc[mask, "coverage_gain_ci_lower"] = gain[0]
        summary.loc[mask, "coverage_gain_ci_upper"] = gain[1]
        summary.loc[mask, "passed"] = verdicts[cell]
        summary.loc[mask, "property_passed"] = joint


def _overfit_positive_rule(se_ratio: Interval, coverage: Interval, margins: Margins) -> bool:
    """Neither understated nor outside the study's own sanity screen.

    The floor is this family's, and the ceiling is the sanity band's *upper* limit, so the
    cross-fit arm is held to the screen any other estimator answers to.  Coverage is not read:
    the arm's claim is about the standard error it reports, and the pair's coverage clause is
    published separately by :func:`_paired_cell_verdicts`.
    """
    return bool(se_ratio.low >= OVERFIT_SE_FLOOR and se_ratio.high <= margins.se_ratio_sanity[1])


def _clustered_positive_rule(se_ratio: Interval, coverage: Interval, margins: Margins) -> bool:
    """Two-sided on the SE ratio, and calibrated coverage beside it.

    The same pair of statements :func:`apply_shared_verdicts` puts on an
    ``interval_calibration`` cell, and needed for the same reason: a cluster-robust variance
    inflated by a constant keeps coverage inside its band while failing the ratio, and one
    that is right on average but wrong replication by replication does the reverse.
    """
    return bool(
        se_ratio.within(*margins.calibration_se_ratio)
        and coverage.within(*margins.calibration_coverage)
    )


def crossfit_overfitting_verdicts(
    summary: pd.DataFrame,
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    positive_cell: str,
    control_cell: str = "in_sample_control",
) -> None:
    """Require honest cross-fitted inference and a deliberately optimistic control.

    The cross-fit arm claims a standard error that is neither understated nor outside the
    study's own sanity screen.  The control claims the opposite, that fitting the same
    flexible learner in sample understates it by a wide margin.  Cross-fitting then has to
    buy coverage the in-sample fit does not have, on the same draws.

    The rule itself lives in :func:`_paired_cell_verdicts`, which the clustered family also
    states, for the reason
    :func:`~tests.studies.evidence.properties.coverage_gain_interval` is written once: a
    statistic written twice is a statistic that can be changed once.  The study supplies only
    the name of its positive arm.

    See Also
    --------
    _paired_cell_verdicts : The shared rule this states the cross-fit arm's half of.
    """
    _paired_cell_verdicts(
        summary,
        rows,
        record,
        family="crossfit_overfitting",
        positive_cell=positive_cell,
        control_cell=control_cell,
        positive_rule=_overfit_positive_rule,
        control_ceiling=OVERFIT_SE_CONTROL_CEILING,
        gain_floor=OVERFIT_COVERAGE_GAIN,
    )


def clustered_inference_verdicts(
    summary: pd.DataFrame,
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    positive_cell: str = "cluster_robust",
    control_cell: str = "iid_control",
) -> None:
    """Require calibrated cluster-robust inference and a deliberately IID control.

    The cluster-robust arm claims a calibrated standard error and calibrated coverage.  The
    control claims the opposite, that treating correlated rows as independent understates the
    standard error by a wide margin.  The cluster-robust variance then has to buy coverage the
    IID variance does not have, on the same draws and from the same point estimate.

    See Also
    --------
    _paired_cell_verdicts : The shared rule this states the cluster-robust arm's half of.
    """
    _paired_cell_verdicts(
        summary,
        rows,
        record,
        family="clustered_inference",
        positive_cell=positive_cell,
        control_cell=control_cell,
        positive_rule=_clustered_positive_rule,
        control_ceiling=CLUSTER_ROBUST_CONTROL_SE_CEILING,
        gain_floor=CLUSTERED_COVERAGE_GAIN,
    )


#: The fold-policy family, the arm every other arm is differenced against, and the role
#: every one of its cells carries.
#:
#: The family is **reported, not gated**, and that is a scientific statement rather than a
#: convenience.  A fold policy that reads the treatment or the outcome is refused, so the
#: comparison cannot be a claim about a construction the package supplies.  What it can do
#: is detect a failure: ``docs/roadmap.md`` records that such a diagnostic can show a
#: policy behaving badly and cannot supply an inference result.  Gating it would publish a
#: verdict of the shape "this policy is valid", which no cell here establishes -- a paired
#: coverage difference inside its interval is equally consistent with both policies being
#: right and with both being wrong in the same direction.
#:
#: ``role`` is what keeps that visible in the committed rows.  A third role is worth its
#: cost for the reason :class:`~tests.studies.evidence.properties.PropertyCell` gives for
#: the second: published without the distinction, a ``passed`` column says the same word
#: about an estimator that met a declared margin and about one whose numbers were merely
#: recorded.
FOLD_POLICY_FAMILY = "fold_policy"
FOLD_POLICY_REFERENCE_CELL = "unstratified"
DIAGNOSTIC_ROLE = "diagnostic"

#: The verdict columns every reader takes from ``properties.csv``, in published order.
PROPERTY_TABLE_COLUMNS = ("property", "cell", "role", "passed", "property_passed")


def diagnostic_rows_state_no_verdict(summary: pd.DataFrame) -> None:
    """Mark every :data:`DIAGNOSTIC_ROLE` row as stating no verdict.

    A diagnostic row publishes its readings beside the verdict rows and is never scored, as
    the coverage, calibration and joint-coverage readers already treat it, so both of its
    verdict columns read ``True``.

    Parameters
    ----------
    summary : pandas.DataFrame
        A property summary with a ``role`` column; changed in place.
    """
    diagnostic = summary["role"] == DIAGNOSTIC_ROLE
    summary.loc[diagnostic, "passed"] = True
    summary.loc[diagnostic, "property_passed"] = True


def empty_property_table() -> pd.DataFrame:
    """The ``properties.csv`` of a record that declares no property cell: no row, every column."""
    return pd.DataFrame(
        {
            name: pd.Series(dtype=bool if name.endswith("passed") else str)
            for name in PROPERTY_TABLE_COLUMNS
        }
    )


def read_property_table(record: StudyRecord) -> pd.DataFrame:
    """Read a record's committed ``properties.csv``.

    A record that declares no property cell publishes no property row, so its table is
    :func:`empty_property_table` and its file is not read: what a reader sees then follows from
    the declaration, not from the bytes one run wrote.

    Parameters
    ----------
    record : StudyRecord
        The study whose table is read.

    Returns
    -------
    pandas.DataFrame
        The committed table, or :func:`empty_property_table` for a record without property cells.
    """
    if not record.property_cells:
        return empty_property_table()
    return pd.read_csv(record.artifact("properties.csv"))


def fold_policy_seed(record: StudyRecord) -> int:
    """Return the sample seed shared by every arm of a fold-policy diagnostic.

    The registering study is part of the hash, so a study-specific family cannot collide
    with an inherited cell through numeric seed offsets. The family label keeps this stream
    distinct from a gated cell in the same study, while every diagnostic arm deliberately
    shares it for paired comparisons.
    """
    return stream_seed(record, FOLD_POLICY_FAMILY, "sample")


def fold_policy_strata(data: CausalData, policy: str) -> np.ndarray | None:
    """Resolve a diagnostic fold policy to the strata vector it names."""
    if policy == FOLD_POLICY_REFERENCE_CELL:
        return None
    if policy == "treatment_stratified":
        return np.asarray(data.treatment, dtype=float)
    if policy == "treatment_outcome_stratified":
        outcome = np.where(data.observed, data.outcome, -1.0)
        codes = np.unique(np.column_stack([data.treatment, outcome]), axis=0, return_inverse=True)[
            1
        ]
        return np.asarray(codes, dtype=float)
    raise ValueError(f"unknown fold policy: {policy!r}")


def make_fold_policy_cells(
    record: StudyRecord,
    *,
    policies: Sequence[str],
    dgp: Any,
    outcome_learner: Callable[[], Any],
    treatment_learner: Callable[[], Any],
    n: int,
    replicates: int,
    estimand: str = "ate",
) -> tuple[PropertyCell, ...]:
    """Build paired diagnostic cells with one seed and the shared reporting role."""
    seed = fold_policy_seed(record)
    return tuple(
        PropertyCell(
            property=FOLD_POLICY_FAMILY,
            cell=policy,
            dgp=dgp,
            outcome_learner=outcome_learner,
            treatment_learner=treatment_learner,
            n=n,
            replicates=replicates,
            seed=seed,
            role=DIAGNOSTIC_ROLE,
            estimand=estimand,
        )
        for policy in policies
    )


def fold_policy_diagnostics(
    summary: pd.DataFrame,
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    reference_cell: str = FOLD_POLICY_REFERENCE_CELL,
) -> None:
    """Report each fold policy's coverage and its paired difference from the reference.

    Every cell of the family keeps the exact coverage interval
    :func:`~tests.studies.evidence.properties.summarize_cells` already computed, and every
    cell but the reference gains the resampled difference between its coverage and the
    reference's.  The difference is paired on ``replicate``, which is why the three cells
    share a seed: the samples are identical and only the outer split differs, so the
    difference is a statement about the split rather than two rates subtracted.

    No margin is read and no verdict is formed.  ``passed`` and ``property_passed`` are set
    to ``True`` for every row, meaning the diagnostic was computed and its numbers are
    published, and the published ``role`` is what says so.
    :func:`tests.studies.evidence.document.property_table` renders a diagnostic row as
    "reported" rather than "pass" for the same reason.

    Parameters
    ----------
    summary : pandas.DataFrame
        The cell summary, which this writes the paired interval and both flags on.
    rows : pandas.DataFrame
        The replication rows every arm was emitted from, paired on ``replicate``.
    record : StudyRecord
        Supplies the resampling budget, the confidence level and the seed stream.
    reference_cell : str
        The arm the others are differenced against.

    Raises
    ------
    ValueError
        When the reference arm is missing, or when a cell of the family was published
        under a role other than :data:`DIAGNOSTIC_ROLE`.
    """
    mask = summary["property"] == FOLD_POLICY_FAMILY
    if not mask.any():
        return
    margins = record.margins
    selected = rows.loc[rows["property"] == FOLD_POLICY_FAMILY]
    reference = selected.loc[selected["cell"] == reference_cell]
    if reference.empty:
        raise ValueError(
            f"{FOLD_POLICY_FAMILY} has no {reference_cell!r} arm, so there is nothing to "
            f"difference the other policies against"
        )
    roles = set(summary.loc[mask, "role"].astype(str))
    if roles != {DIAGNOSTIC_ROLE}:
        raise ValueError(
            f"{FOLD_POLICY_FAMILY} publishes roles {sorted(roles)}; every cell of a "
            f"reported family carries {DIAGNOSTIC_ROLE!r}, because the column is what "
            f"tells a reader the row states no verdict"
        )
    for cell in sorted(summary.loc[mask, "cell"]):
        row_mask = mask & (summary["cell"] == cell)
        if cell != reference_cell:
            low, high = coverage_gain_interval(
                selected.loc[selected["cell"] == cell],
                reference,
                replicates=margins.bootstrap_replicates,
                confidence_level=margins.confidence_level,
                seed=stream_seed(record, FOLD_POLICY_FAMILY, cell),
            )
            summary.loc[row_mask, "coverage_gain_ci_lower"] = low
            summary.loc[row_mask, "coverage_gain_ci_upper"] = high
        summary.loc[row_mask, "passed"] = True
        summary.loc[row_mask, "property_passed"] = True


#: The summary columns :func:`report_labelled` fills.  They gate nothing.
LABELLED_COLUMNS = ("sparse_arm_replicates", "sparse_arm_coverage", "supported_coverage")


def report_labelled(summary: pd.DataFrame, rows: pd.DataFrame, *, flag: str = "sparse_arm") -> None:
    """Report, per cell, the replicates whose estimate carried a shown label, and both coverages.

    A row's ``flag`` is ``1`` when the estimate it reads carried the label (X151-F5's
    ``"sparse_arm_plugin"`` by default) and ``0`` otherwise; a row without one, such as a derived
    control, has ``NaN``.  For each cell with a flagged row the summary gets the labelled count
    (``sparse_arm_replicates``), the coverage of the labelled replicates
    (``sparse_arm_coverage``) and that of the others (``supported_coverage``), each ``NaN`` when
    its side is empty.  No verdict reads them: the gate reads every shown interval.  Rows that
    carry no ``flag`` column leave the summary unchanged.

    Parameters
    ----------
    summary : pandas.DataFrame
        The summary, updated in place; it must hold :data:`LABELLED_COLUMNS`.
    rows : pandas.DataFrame
        The replication rows, with ``property``, ``cell`` and ``covered``.
    flag : str, default "sparse_arm"
        The row column that marks a labelled estimate.
    """
    if flag not in rows.columns:
        return
    for (property_name, cell), group in rows.groupby(["property", "cell"], sort=False):
        flags = pd.to_numeric(group[flag], errors="coerce")
        if flags.isna().all():
            continue
        labelled = flags.fillna(0.0).to_numpy(dtype=float) > 0.5
        covered = group["covered"].to_numpy(dtype=float)
        mask = (summary["property"] == property_name) & (summary["cell"] == cell)
        summary.loc[mask, "sparse_arm_replicates"] = int(labelled.sum())
        summary.loc[mask, "sparse_arm_coverage"] = (
            float(covered[labelled].mean()) if labelled.any() else np.nan
        )
        summary.loc[mask, "supported_coverage"] = (
            float(covered[~labelled].mean()) if (~labelled).any() else np.nan
        )


def finish(summary: pd.DataFrame, rates: list[dict[str, Any]]) -> pd.DataFrame:
    """Append the rate rows and put the table in its published order.

    ``property_passed`` defaults to the row's own verdict and is overwritten only by a
    property whose claim needs more than one cell to establish.  Publishing
    both columns is what lets a row state its own rule without losing the joint claim: the
    alternative, broadcasting one scalar across the property, made a deliberately in-sample
    control report the cross-fit arm's verdict as though it were its own.
    """
    summary = pd.concat([summary, pd.DataFrame(rates)], ignore_index=True)
    summary["passed"] = summary["passed"].astype(bool)
    # ``where`` rather than a whole-column default: the rate rows are built from
    # ``dict.fromkeys(summary.columns, nan)``, and a property with a cross-row claim wrote
    # the column only on its own rows.  Everything else is left unset, and ``astype(bool)``
    # would silently publish both ``NaN`` and ``None`` as ``True``.
    joint = summary["property_passed"]
    summary["property_passed"] = joint.where(joint.notna(), summary["passed"]).astype(bool)
    return summary.sort_values(["property", "cell"], ignore_index=True)


def coverage_limit_verdicts(
    summary: pd.DataFrame,
    *,
    family: str,
    floor: float | None = None,
    ceiling: float | None = None,
) -> None:
    """Read a family's exact ``covered`` intervals against a floor and a ceiling, by role.

    A positive row passes when the lower limit of its exact interval is at least ``floor``.
    A control row passes when the upper limit is strictly below ``ceiling``, so a control
    that fails to fail is red.  A :data:`DIAGNOSTIC_ROLE` row publishes its interval and states
    no verdict.  The joint verdict is every gated row's.

    The rows' ``covered`` column need not be a coverage indicator: a family that gates the
    share of draws on which an event happened writes the event there, and the interval is
    that share's exact interval.  The family's declaration says what the column holds.

    Parameters
    ----------
    summary : pandas.DataFrame
        The cell summary; this writes ``passed`` and ``property_passed`` on the family's rows.
    family : str
        The property family.
    floor : float or None
        The least lower limit of a positive row; ``None`` when the family has no positive row.
    ceiling : float or None
        The bound a control row's upper limit must fall below; ``None`` when it has none.

    Raises
    ------
    ValueError
        When a row's role has no limit to read.
    """
    mask = summary["property"] == family
    passes: list[bool] = []
    for index in summary.index[mask]:
        role = str(summary.loc[index, "role"])
        coverage = summary_interval(summary, index, "coverage")
        if role == DIAGNOSTIC_ROLE:
            summary.loc[index, "passed"] = True
            continue
        if role == "positive" and floor is not None:
            passed = bool(coverage.low >= floor)
        elif role == "control" and ceiling is not None:
            passed = bool(coverage.high < ceiling)
        else:
            raise ValueError(f"{family} has a {role!r} row and no limit for that role")
        summary.loc[index, "passed"] = passed
        passes.append(passed)
    if mask.any():
        summary.loc[mask, "property_passed"] = bool(passes) and all(passes)


def reported_verdicts(summary: pd.DataFrame, *, families: Sequence[str]) -> None:
    """Publish the rows of reported families, which state no verdict.

    Every row of each family must carry :data:`DIAGNOSTIC_ROLE`, which is what tells a
    reader the row states no verdict; ``passed`` and ``property_passed`` are ``True`` for them,
    as :func:`fold_policy_diagnostics` sets them.

    Parameters
    ----------
    summary : pandas.DataFrame
        The cell summary.
    families : Sequence of str
        The reported families.

    Raises
    ------
    ValueError
        When a row of a reported family carries another role.
    """
    mask = summary["property"].isin(list(families))
    roles = set(summary.loc[mask, "role"].astype(str))
    if roles - {DIAGNOSTIC_ROLE}:
        raise ValueError(
            f"reported families {sorted(families)} publish roles {sorted(roles)}; every row of a "
            f"reported family carries {DIAGNOSTIC_ROLE!r}"
        )
    summary.loc[mask, "passed"] = True
    summary.loc[mask, "property_passed"] = True


#: The ``few_cluster_reference`` family, and what the upper bound of its ``iid_t_control``
#: paired ratio, the mean IID SE over the mean cluster SE of the same fits, must fall below.
FEW_CLUSTER_FAMILY = "few_cluster_reference"
FEW_CLUSTER_IID_CONTROL_CEILING = 0.80
#: The control-row columns that publish the two clauses of the IID control.
FEW_CLUSTER_COLUMNS = (
    "paired_se_ratio",
    "paired_se_ratio_ci_lower",
    "paired_se_ratio_ci_upper",
    "paired_positive_se_ratio_ci_upper",
)


def few_cluster_pair(
    summary: pd.DataFrame, groups: Sequence[Sequence[str]], cell: str
) -> tuple[str, str]:
    """The positive and control cells of the declared group that holds ``cell``.

    Parameters
    ----------
    summary : pandas.DataFrame
        The summary whose roles name the positive and the control.
    groups : sequence of sequence of str
        The module's declared groups of the family: the arms of one fit, size law and count.
    cell : str
        One cell of a group.

    Returns
    -------
    tuple of str
        The positive cell and the control cell.

    Raises
    ------
    ValueError
        When no group holds ``cell``, or its group is not one positive and one control cell.
    """
    members = next((tuple(group) for group in groups if cell in group), None)
    if members is None:
        raise ValueError(f"{FEW_CLUSTER_FAMILY}/{cell} is in no declared group")
    selected = summary.loc[
        (summary["property"] == FEW_CLUSTER_FAMILY) & summary["cell"].isin(members)
    ]
    positive = selected.loc[selected["role"] == "positive", "cell"]
    control = selected.loc[selected["role"] == "control", "cell"]
    if len(positive) != 1 or len(control) != 1:
        raise ValueError(
            f"{FEW_CLUSTER_FAMILY} group {members} is not one positive and one control"
        )
    return str(positive.iloc[0]), str(control.iloc[0])


#: The threads that draw a family's bootstrap intervals at once; one when unset. The
#: ``verification`` CI job, which recomputes a study of thousands of cells in one process, sets
#: it to the runner's cores. A fast-tier worker leaves it unset, since each core has a worker.
VERDICT_THREADS_ENV = "CLEVERLY_VERDICT_THREADS"


def verdict_threads() -> int:
    """The threads :data:`VERDICT_THREADS_ENV` asks for, one when it is unset."""
    threads = int(os.environ.get(VERDICT_THREADS_ENV) or 1)
    if threads < 1:
        raise ValueError(f"{VERDICT_THREADS_ENV}={threads} must be at least 1")
    return threads


def _each_interval(draw: Callable[[Any], Any], jobs: Iterable[Any]) -> list[Any]:
    """``draw`` of every job, in order, on :data:`VERDICT_THREADS_ENV` threads.

    Each job seeds its own generator from its cell, so its interval is the same bits on any
    number of threads. NumPy draws, gathers and reduces outside the interpreter lock, so the
    threads run at once and share the study's rows, which worker processes would each hold.
    One thread takes the jobs one at a time, so a generator's frames are not held together.
    """
    threads = verdict_threads()
    if threads == 1:
        return [draw(job) for job in jobs]
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(draw, jobs))


def few_cluster_reference_verdicts(
    summary: pd.DataFrame,
    rows: pd.DataFrame,
    record: StudyRecord,
    groups: Sequence[Sequence[str]],
    *,
    shown_only: bool = False,
    truth_varies: bool = False,
) -> None:
    """The positive, control and reported rules of every ``few_cluster_reference`` cell.

    A ``t_reference`` arm (positive) needs the 99% exact coverage lower bound at the coverage
    floor and the bias inside the equivalence margin. An ``iid_t_control`` arm (control) must
    show that the law's clustering changes its fit's variance by more than any overstatement the
    SE screen admits, through two clauses that must both hold:

    1. the 99% upper bound of the paired ratio, the mean IID SE over the mean cluster SE of the
       same fits (:func:`~tests.studies.evidence.properties.paired_se_ratio_interval`), is
       below :data:`FEW_CLUSTER_IID_CONTROL_CEILING`;
    2. the paired positive arm's SE-ratio upper bound is at most ``margins.se_ratio_sanity[1]``.

    The paired ratio is the IID SE ratio over the cluster SE ratio, so it reads the cluster
    effect only while the cluster SE is calibrated: a cluster SE inflated by a factor ``c``
    gives a ratio of about ``1/c`` on a law with no cluster effect. Clause 2 bounds ``c``.
    The control row publishes both clauses (:data:`FEW_CLUSTER_COLUMNS`) and keeps its own
    IID SE-ratio interval, which the verdict does not read. A diagnostic arm states no verdict.
    Every cell publishes its SE-ratio interval, because at few clusters excess width is as
    likely as under-coverage. ``clustered-few-cluster-tmle`` and
    ``few-cluster-cross-fitted-ltmle`` both read this one rule.

    A study whose fits can withhold an interval (the X54 floor studies) passes ``shown_only``.
    The SE ratios then read the shown draws (:func:`~tests.studies.evidence.property_failures.shown_mask`: not
    withheld, with a finite positive SE), and the paired ratio the draws both arms show; a withheld draw stays a miss in the coverage the
    shared summary computed over every draw. A cell with fewer than two such draws publishes
    no SE ratio, and its control fails: no clause can be read.

    Parameters
    ----------
    summary : pandas.DataFrame
        The summary, updated in place.
    rows : pandas.DataFrame
        The replication rows.
    record : StudyRecord
        The study, for its margins and seed streams.
    groups : sequence of sequence of str
        The module's declared groups of the family (``PROPERTY_GROUPS``), which pair each
        control with its positive arm.
    shown_only : bool, default False
        Read the SE ratios on the shown draws, as above.
    truth_varies : bool, default False
        Read the SE ratio's spread off the errors against each draw's truth (X54 plan 5.7), as
        :func:`few_cluster_rule` does with the same keyword.
    """
    margins = record.margins
    family = summary["property"] == FEW_CLUSTER_FAMILY
    shown_by_cell: dict[str, pd.DataFrame] = {}

    def cell_rows(cell: str) -> pd.DataFrame:
        # Indexed once per frame: a boolean scan of every row per call cost minutes on a study
        # of millions of rows.
        found = pf.cell_frame(rows, FEW_CLUSTER_FAMILY, cell)
        selected = rows.iloc[:0] if found is None else found
        if not shown_only:
            return selected
        if cell not in shown_by_cell:
            # The shown subset is no longer the accounted cell, so it pairs on replicate ids
            # alone.
            shown_by_cell[cell] = selected.loc[
                pf.shown_mask(selected), ["replicate", "estimate", "std_error", "truth"]
            ]
        return shown_by_cell[cell]

    def cell_ratio(job: tuple[str, pd.DataFrame]) -> Interval:
        cell, selected = job
        return se_ratio_interval(
            selected,
            replicates=margins.bootstrap_replicates,
            confidence_level=margins.confidence_level,
            seed=stream_seed(record, FEW_CLUSTER_FAMILY, cell),
            truth_varies=truth_varies,
        )

    def paired_frames(cell: str) -> tuple[str, pd.DataFrame, pd.DataFrame]:
        positive, _ = few_cluster_pair(summary, groups, cell)
        control_rows, positive_rows = cell_rows(cell), cell_rows(positive)
        if shown_only:
            both = np.intersect1d(control_rows["replicate"], positive_rows["replicate"])
            control_rows = control_rows.loc[control_rows["replicate"].isin(both)]
            positive_rows = positive_rows.loc[positive_rows["replicate"].isin(both)]
        return cell, control_rows, positive_rows

    def paired_ratio(job: tuple[str, pd.DataFrame, pd.DataFrame]) -> PairedSpreadRatio | None:
        cell, control_rows, positive_rows = job
        if shown_only and len(control_rows) < 2:
            return None
        return paired_se_ratio_interval(
            control_rows,
            positive_rows,
            replicates=margins.bootstrap_replicates,
            confidence_level=margins.confidence_level,
            seed=stream_seed(record, FEW_CLUSTER_FAMILY, cell),
        )

    readable: list[tuple[Any, str]] = []
    for index in summary.index[family.to_numpy()]:
        cell = str(summary.loc[index, "cell"])
        if shown_only and len(cell_rows(cell)) < 2:
            summary.loc[index, ["se_ratio_ci_lower", "se_ratio_ci_upper"]] = np.nan
            continue
        readable.append((index, cell))
    ratios = _each_interval(cell_ratio, ((cell, cell_rows(cell)) for _, cell in readable))
    for (index, _), ratio in zip(readable, ratios, strict=True):
        summary.loc[index, "se_ratio_ci_lower"] = ratio.low
        summary.loc[index, "se_ratio_ci_upper"] = ratio.high
    by_cell = {str(summary.loc[i, "cell"]): i for i in summary.index[family.to_numpy()]}
    controls = [cell for cell, i in by_cell.items() if str(summary.loc[i, "role"]) == "control"]
    paired_ratios = dict(
        zip(
            controls,
            _each_interval(paired_ratio, (paired_frames(cell) for cell in controls)),
            strict=True,
        )
    )
    for index in summary.index[family.to_numpy()]:
        cell = str(summary.loc[index, "cell"])
        role = str(summary.loc[index, "role"])
        if role == "positive":
            summary.loc[index, "passed"] = bool(
                summary.loc[index, "coverage_ci_lower"] >= margins.coverage_floor
                and summary.loc[index, "bias_equivalent"]
            )
        elif role == "control":
            positive, _ = few_cluster_pair(summary, groups, cell)
            paired = paired_ratios[cell]
            if paired is None:  # fewer than two draws that both arms show
                summary.loc[index, "passed"] = False
                summary.loc[index, "property_passed"] = False
                continue
            positive_high = float(summary.loc[by_cell[positive], "se_ratio_ci_upper"])
            summary.loc[index, "paired_se_ratio"] = paired.ratio
            summary.loc[index, "paired_se_ratio_ci_lower"] = paired.interval.low
            summary.loc[index, "paired_se_ratio_ci_upper"] = paired.interval.high
            summary.loc[index, "paired_positive_se_ratio_ci_upper"] = positive_high
            summary.loc[index, "passed"] = bool(
                paired.interval.high < FEW_CLUSTER_IID_CONTROL_CEILING
                and positive_high <= margins.se_ratio_sanity[1]
            )
        else:
            summary.loc[index, "passed"] = True
        summary.loc[index, "property_passed"] = summary.loc[index, "passed"]


#: The family of the RM40b witness study.  The last ``__`` segment of a cell name is its
#: kind, and the kind selects the rule (RM40 plan section 5.5).
ONE_WRONG_FAMILY = "one_wrong_inference"
#: Columns the family adds to a property summary: the declared bias sign of a control, the
#: growth control's signed difference of standardized biases, and its bootstrap interval.
ONE_WRONG_COLUMNS = ("predicted_sign", "growth", "growth_ci_lower", "growth_ci_upper")


def one_wrong_kind(cell: str) -> str:
    """The rule a ``one_wrong_inference`` cell answers to: the last ``__`` segment."""
    return cell.rsplit("__", 1)[-1]


def one_wrong_stem(cell: str) -> str:
    """A cell's setting and estimand, without its kind or its ladder size.

    ``q_wrong_g_slow_n4000__ate__first_order`` and ``q_wrong_g_slow__ate__growth`` share
    the stem ``q_wrong_g_slow__ate``, which is what a declared bias sign is keyed by.
    """
    setting, estimand, _kind = cell.split("__")
    return f"{re.sub(r'_n[0-9]+$', '', setting)}__{estimand}"


def one_wrong_inference_verdicts(
    summary: pd.DataFrame,
    rows: pd.DataFrame,
    record: StudyRecord,
    *,
    predicted_signs: Mapping[str, int],
    ladders: Mapping[str, tuple[int, ...]],
) -> list[dict[str, Any]]:
    """Apply rules C, V and F to the family's rows and return the growth rows of rule G.

    ``conservative`` (C) witnesses the conservative case of a correctly specified
    parametric mechanism: the 99% bootstrap interval of the SE ratio lies wholly above the
    calibration band's upper limit, coverage clears the floor and the bias is inside the
    margin.  It asserts a too-large standard error on purpose, so a future projected variance
    (X36) is a result-determining change that re-declares the cell.

    ``valid`` (V) is the accuracy rule: coverage clears the floor, the bias is inside the
    margin and the SE ratio is inside the sanity band.  Its bootstrap SE-ratio interval is
    published and decides nothing.

    ``first_order`` (F) is a one-sided control.  Its bias interval must lie wholly beyond the
    margin on the side of the design's predicted sign, ``predicted_signs[stem]``, and its SE
    ratio inside :data:`UNION_MODEL_SE_BAND`.

    ``growth`` (G) is the signed difference ``s (bias/SD)(largest n) - s (bias/SD)(smallest
    n)`` over the ladder ``ladders[setting]``, with independent bootstrap draws per rung.  It
    passes when the lower bound of its 99% interval lies above zero.
    """
    margins = record.margins
    family = summary["property"] == ONE_WRONG_FAMILY
    for index in summary.index[family]:
        cell = str(summary.loc[index, "cell"])
        kind = one_wrong_kind(cell)
        group = rows.loc[(rows["property"] == ONE_WRONG_FAMILY) & (rows["cell"] == cell)]
        row = summary.loc[index]
        bias = bool(row["bias_equivalent"])
        floor = float(row["coverage_ci_lower"]) >= margins.coverage_floor
        if kind in {"conservative", "valid"}:
            ratio = ratio_intervals(
                group,
                replicates=margins.bootstrap_replicates,
                confidence_level=margins.confidence_level,
                seed=stream_seed(record, ONE_WRONG_FAMILY, cell),
            )["se_ratio"]
            summary.loc[index, "se_ratio_ci_lower"] = ratio.low
            summary.loc[index, "se_ratio_ci_upper"] = ratio.high
            if kind == "conservative":
                passed = ratio.low > margins.calibration_se_ratio[1] and floor and bias
            else:
                low, high = margins.se_ratio_sanity
                passed = floor and bias and low <= float(row["se_ratio"]) <= high
        elif kind == "first_order":
            sign = predicted_signs[one_wrong_stem(cell)]
            summary.loc[index, "predicted_sign"] = sign
            margin = float(row["bias_margin"])
            beyond = (
                float(row["bias_ci_upper"]) < -margin
                if sign < 0
                else float(row["bias_ci_lower"]) > margin
            )
            low, high = UNION_MODEL_SE_BAND
            passed = beyond and low <= float(row["se_ratio"]) <= high
        else:
            raise ValueError(f"{cell} has no {ONE_WRONG_FAMILY} rule for its kind {kind!r}")
        summary.loc[index, "passed"] = bool(passed)

    growth: list[dict[str, Any]] = []
    for cell in record.property_cells.get(ONE_WRONG_FAMILY, ()):
        if one_wrong_kind(cell) != "growth":
            continue
        setting, estimand, _kind = cell.split("__")
        sign = predicted_signs[one_wrong_stem(cell)]
        sizes = ladders[setting]
        standardized: list[np.ndarray] = []
        observed: list[float] = []
        for size in (sizes[0], sizes[-1]):
            rung = f"{setting}_n{size}__{estimand}__first_order"
            errors = rows.loc[(rows["property"] == ONE_WRONG_FAMILY) & (rows["cell"] == rung)]
            values = (errors["estimate"] - errors["truth"]).to_numpy(dtype=float)
            observed.append(standardized_bias(values))
            standardized.append(
                standardized_bias_draws(
                    values,
                    replicates=margins.bootstrap_replicates,
                    seed=stream_seed(record, ONE_WRONG_FAMILY, cell, size),
                )
            )
        interval = percentile_interval(
            sign * (standardized[1] - standardized[0]), confidence_level=margins.confidence_level
        )
        built: dict[str, Any] = dict.fromkeys(summary.columns, np.nan)
        built.update(
            {
                "property": ONE_WRONG_FAMILY,
                "cell": cell,
                "role": "control",
                "predicted_sign": sign,
                "growth": sign * (observed[1] - observed[0]),
                "growth_ci_lower": interval.low,
                "growth_ci_upper": interval.high,
                "passed": bool(interval.low > 0.0),
                "property_passed": None,
            }
        )
        growth.append(built)
    return growth


# ---- the failure accounting's family rules (RM39 part b2, rev 3 D3') -------------------------
#
# One declared clause tree per family whose whole verdict a function above computes.  Each
# clause reads one statistic type and names its target, and every threshold is the name the
# verdict function reads, never a copied number.  A module that adds a conjunct, or computes a
# family itself, declares its own rule in ``PROPERTY_RULES``, which takes precedence over the
# shared one here (D3'a).  The reproduction and differential tests of
# ``tests/unit/test_method_evidence.py`` hold each rule to the function it restates.


def _union_clauses() -> tuple[pf.Clause, ...]:
    def band(ctx: pf.Context) -> tuple[float, float]:
        return UNION_MODEL_SE_BAND

    return (
        pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
        pf.bias_clause("bias discriminated", kind="beyond", applies=pf.roles("control")),
        pf.se_point_clause(
            "se ratio in union band", band=band, applies=pf.roles("positive", "control")
        ),
    )


def _union_rule() -> pf.FamilyRule:
    return pf.FamilyRule(
        families=frozenset(UNION_MODEL_FAMILIES),
        shared="robustness_verdicts",
        clauses=_union_clauses(),
    )


def robustness_rule(
    *, family: str = "double_robustness", alternative_truths: Mapping[str, float]
) -> pf.FamilyRule:
    """The rule of :func:`robustness_verdicts` and then :func:`alternative_target_verdicts`.

    A module whose ``both_wrong`` control reads an exact limit declares this rule in its
    ``PROPERTY_RULES`` with the mapping it passes to :func:`alternative_target_verdicts`.  The
    rule is the shared union-model rule plus an S1 equivalence of each named control to its
    limit, which feeds that row's ``passed``.

    Parameters
    ----------
    family : str
        The union-model family the controls are filed under.
    alternative_truths : Mapping[str, float]
        The exact limit of each control cell, by cell name.

    Returns
    -------
    FamilyRule
        The rule.

    Raises
    ------
    ValueError
        When ``family`` is no union-model family, or the mapping names no cell.
    """
    if family not in UNION_MODEL_FAMILIES:
        raise ValueError(f"{family} is not a union-model family")
    if not alternative_truths:
        raise ValueError(f"{family} names no alternative target")
    truths = {str(cell): float(value) for cell, value in alternative_truths.items()}

    def alternative(ctx: pf.Context, row: pd.Series) -> float:
        return truths[str(row["cell"])]

    return pf.FamilyRule(
        families=frozenset({family}),
        shared="alternative_target_verdicts",
        clauses=(
            *_union_clauses(),
            pf.bias_clause(
                "alternative bias equivalent",
                kind="equivalent",
                applies=pf.cells(*truths),
                prefix="alternative_bias",
                truth=alternative,
            ),
        ),
    )


def _root_n_rule() -> pf.FamilyRule:
    def floor(ctx: pf.Context) -> float:
        return ctx.margins.coverage_floor

    def sanity(ctx: pf.Context) -> tuple[float, float]:
        return ctx.margins.se_ratio_sanity

    return pf.FamilyRule(
        families=frozenset({"root_n_and_efficiency"}),
        shared="apply_shared_verdicts",
        clauses=(
            pf.proportion_clause(
                "coverage floor",
                statistic="S2",
                judge=pf.floor_judge(floor),
                applies=pf.roles("positive"),
            ),
            pf.se_point_clause("se ratio sanity", band=sanity, applies=pf.roles("positive")),
            pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
            pf.proportion_clause(
                "coverage resolves",
                statistic="S2",
                judge=pf.resolve_judge,
                applies=pf.roles("control"),
            ),
        ),
    )


def _rate_ladder(row: pd.Series) -> tuple[str, str, str, tuple[str, ...]]:
    """The root-n ladder, statistic and seed labels of a ``root_n_rate`` row (:func:`_rate_row`)."""
    cell = str(row["cell"])
    label, suffix = cell.rsplit("__", 1) if "__" in cell else ("", cell)
    statistic = {"empirical_sd": "spread", "reported_se": "reported"}[suffix]
    prefix = f"{label}__" if label else ""
    return (
        "root_n_and_efficiency",
        prefix,
        statistic,
        ("root_n_rate", *([label] if label else []), suffix),
    )


def _root_n_slope(ctx: pf.Context, row: pd.Series, interval: Interval) -> pf.Judged:
    fitted = Rate(float(row["slope"]), interval)
    low, high = ROOT_N_SLOPE - ROOT_N_SLOPE_MARGIN, ROOT_N_SLOPE + ROOT_N_SLOPE_MARGIN
    passed = fitted.equivalent_to(ROOT_N_SLOPE, ROOT_N_SLOPE_MARGIN) and fitted.excludes(
        EXCLUDED_SLOPE
    )
    return pf.Judged(min(interval.low - low, high - interval.high), bool(passed))


def _rate_rule() -> pf.FamilyRule:
    return pf.FamilyRule(
        families=frozenset({"root_n_rate"}),
        shared="apply_shared_verdicts",
        clauses=(
            pf.rate_slope_clause(
                "slope in root-n band",
                judge=_root_n_slope,
                ladder=_rate_ladder,
                applies=lambda ctx, row: True,
            ),
        ),
    )


def _testing_rules() -> tuple[pf.FamilyRule, ...]:
    def ceiling(ctx: pf.Context) -> float:
        return ctx.margins.alpha + ctx.margins.type_i_margin

    def floor(ctx: pf.Context) -> float:
        return ctx.margins.coverage_floor

    def every(ctx: pf.Context, row: pd.Series) -> bool:
        return True

    return (
        pf.FamilyRule(
            families=frozenset({"type_i_error"}),
            shared="apply_shared_verdicts",
            clauses=(
                pf.proportion_clause(
                    "rejection ceiling",
                    statistic="S3",
                    judge=pf.ceiling_judge(ceiling),
                    applies=every,
                ),
                pf.proportion_clause(
                    "coverage floor", statistic="S2", judge=pf.floor_judge(floor), applies=every
                ),
            ),
        ),
        pf.FamilyRule(
            families=frozenset({"power"}),
            shared="apply_shared_verdicts",
            clauses=(
                pf.proportion_clause(
                    "rejection floor",
                    statistic="S3",
                    judge=pf.floor_judge(lambda ctx: MINIMUM_POWER),
                    applies=every,
                ),
            ),
        ),
        pf.FamilyRule(
            families=frozenset({WARNING_RATE_FAMILY}),
            shared="warning_rate_verdicts",
            clauses=(
                pf.proportion_clause(
                    "false warnings under the ceiling",
                    statistic="S3",
                    judge=pf.ceiling_judge(ceiling),
                    applies=pf.roles("positive"),
                ),
                pf.proportion_clause(
                    "warnings above the ceiling",
                    statistic="S3",
                    judge=pf.above_judge(ceiling),
                    applies=pf.roles("control"),
                ),
            ),
        ),
    )


def _calibration_kind(row: pd.Series) -> str:
    if str(row["role"]) == "positive":
        return "positive"
    return str(row["cell"]).rsplit("__", 1)[-1]


def calibration_rule(*, efficiency_band: tuple[float, float] | None) -> pf.FamilyRule:
    """The ``interval_calibration`` rule of :func:`calibration_verdicts` (rev 3 D3'd).

    The band is the argument :func:`calibration_verdicts` receives, declared explicitly: a
    module that passes a band declares ``calibration_rule(efficiency_band=...)`` in its
    ``PROPERTY_RULES``, and the shared rule has none.

    Parameters
    ----------
    efficiency_band : tuple of float or None
        The study's ``EFFICIENCY_RATIO_BAND``, or ``None`` when the study claims no efficiency.

    Returns
    -------
    FamilyRule
        The rule.
    """

    def seed(ctx: pf.Context, row: pd.Series) -> int:
        return stream_seed(ctx.record, "interval_calibration", str(row["cell"]))

    def calibration_ratio(ctx: pf.Context) -> tuple[float, float]:
        return ctx.margins.calibration_se_ratio

    def band_of(ctx: pf.Context) -> tuple[float, float]:
        assert efficiency_band is not None
        return efficiency_band

    def kind(name: str, *, band: bool | None = None) -> pf.Applies:
        declared = efficiency_band is not None

        def applies(ctx: pf.Context, row: pd.Series) -> bool:
            return _calibration_kind(row) == name and (band is None or band == declared)

        return applies

    def leaves(side: Literal["below", "above"]) -> pf.Judge:
        def judge(ctx: pf.Context, row: pd.Series, iv: Interval) -> pf.Judged:
            low, high = ctx.margins.calibration_se_ratio
            slack = low - iv.high if side == "below" else iv.low - high
            return pf.Judged(slack, se_ratio_leaves_band(iv, (low, high), side))

        return judge

    clauses = [
        pf.se_interval_clause(
            "se ratio in calibration band",
            which="se_ratio",
            judge=pf.band_judge(calibration_ratio),
            seed=seed,
            applies=kind("positive"),
        ),
        pf.proportion_clause(
            "coverage in calibration band",
            statistic="S2",
            judge=pf.band_judge(lambda ctx: ctx.margins.calibration_coverage),
            applies=kind("positive"),
        ),
        *(
            pf.se_interval_clause(
                f"{which.replace('_', ' ')} in efficiency band",
                which=which,
                judge=pf.band_judge(band_of),
                seed=seed,
                applies=kind("positive", band=True),
            )
            for which in ("efficiency_empirical", "efficiency_reported")
        ),
        *(
            pf.se_interval_clause(
                _se_control_clause(control, side),
                which="se_ratio",
                judge=leaves(side),
                seed=seed,
                applies=kind(control),
            )
            for control, side in SE_CONTROL_SIDES.items()
        ),
        *(
            pf.proportion_clause(
                clause,
                statistic="S2",
                judge=pf.below_judge(lambda ctx: ctx.margins.calibration_coverage[0]),
                applies=kind(control),
            )
            for control, clause in COVERAGE_CONTROLS.items()
        ),
        pf.se_interval_clause(
            "efficiency above band",
            which="efficiency_empirical",
            judge=pf.above_judge(lambda ctx: band_of(ctx)[1]),
            seed=seed,
            applies=kind("noise_control", band=True),
        ),
        pf.se_interval_clause(
            "noise se ratio below band",
            which="se_ratio",
            judge=leaves("below"),
            seed=seed,
            applies=kind("noise_control", band=False),
        ),
    ]
    return pf.FamilyRule(
        families=frozenset({"interval_calibration"}),
        shared="calibration_verdicts",
        clauses=tuple(clauses),
    )


def _simultaneous_rule() -> pf.FamilyRule:
    return simultaneous_rule()


def simultaneous_rule(
    reference_thresholds: Mapping[str, float | None] | None = None,
) -> pf.FamilyRule:
    """The joint-coverage family's accounting rule, with the reference clause when declared.

    A study that gates a normal-reference control's paired gain passes the threshold of each
    label, as :func:`simultaneous_coverage_verdicts` reads them.  ``band-t-reference`` reports
    that gain and gates only coverage (Fix-2 plan rev 3.3), so it passes none.
    """
    extra = () if reference_thresholds is None else (_reference_gain_clause(reference_thresholds),)
    return pf.FamilyRule(
        families=frozenset({"simultaneous_coverage"}),
        shared="simultaneous_coverage_verdicts",
        clauses=(
            pf.proportion_clause(
                "joint coverage in calibration band",
                statistic="S2",
                judge=pf.band_judge(lambda ctx: ctx.margins.calibration_coverage),
                applies=pf.roles("positive"),
            ),
            pf.proportion_clause(
                "joint coverage below nominal",
                statistic="S2",
                judge=pf.below_judge(lambda ctx: 1.0 - ctx.margins.alpha),
                applies=pf.roles("control"),
            ),
            _scale_gain_clause(),
            *extra,
        ),
    )


def _reference_gain_clause(thresholds: Mapping[str, float | None]) -> pf.Clause:
    """The ``t`` band's paired gain over its normal-reference control, under the aligned fill.

    The analogue of :func:`_scale_gain_clause` for :func:`reference_gain_verdict`: the pair is
    the ``t`` band and the ``reference_control`` cell, and a label without a clause
    (threshold ``None``) always passes.
    """

    def judge(iv: Interval, cell: str) -> pf.Judged:
        threshold = thresholds[reference_label(cell)]
        if threshold is None:
            return pf.Judged(iv.low, True)
        bound = max(float(threshold), SCALE_GAIN_FLOOR)
        return pf.Judged(iv.low - bound, bool(iv.low >= bound))

    def band(cell: str) -> str:
        return f"{reference_label(cell)}__{T_BAND}"

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        interval = Interval(
            float(row["coverage_gain_ci_lower"]), float(row["coverage_gain_ci_upper"])
        )
        return judge(interval, str(row["cell"]))

    def reads(ctx: pf.Context, row: pd.Series) -> list[tuple[str, str]]:
        cell = str(row["cell"])
        return [(SIMULTANEOUS_FAMILY, band(cell)), (SIMULTANEOUS_FAMILY, cell)]

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        cell = str(row["cell"])
        interval = pf.aligned_gain_interval(
            ctx,
            ctx.cell(SIMULTANEOUS_FAMILY, band(cell)),
            ctx.cell(SIMULTANEOUS_FAMILY, cell),
            stream_seed(ctx.record, SIMULTANEOUS_FAMILY, f"{reference_label(cell)}/reference_gain"),
        )
        return [("lost t band uncovered, lost normal band covered", judge(interval, cell))]

    return pf.Clause(
        "joint coverage gain over the normal reference",
        "S7r",
        pf.roles(REFERENCE_ROLE),
        read,
        candidates,
        target="passed",
        imputation=pf.SUPPORT,
        reads=reads,
    )


def _scale_gain_clause() -> pf.Clause:
    """S7s: the band's paired gain over its identity-scale control, under the aligned fill.

    The pair is the band (positive) and the ``scale_control`` cell, so the clause names its
    arms by cell rather than by the ``positive``/``control`` roles :func:`~tests.studies.
    evidence.property_failures.coverage_gain_clause` reads.  It feeds the scale control's own
    verdict.
    """

    def judge(iv: Interval) -> pf.Judged:
        return pf.Judged(iv.low - SCALE_GAIN_FLOOR, bool(iv.low >= SCALE_GAIN_FLOOR))

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return judge(
            Interval(float(row["coverage_gain_ci_lower"]), float(row["coverage_gain_ci_upper"]))
        )

    def reads(ctx: pf.Context, row: pd.Series) -> list[tuple[str, str]]:
        cell = str(row["cell"])
        return [(SIMULTANEOUS_FAMILY, scale_band_cell(cell)), (SIMULTANEOUS_FAMILY, cell)]

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        cell = str(row["cell"])
        interval = pf.aligned_gain_interval(
            ctx,
            ctx.cell(SIMULTANEOUS_FAMILY, scale_band_cell(cell)),
            ctx.cell(SIMULTANEOUS_FAMILY, cell),
            scale_gain_seed(ctx.record, cell),
        )
        return [("lost band uncovered, lost identity control covered", judge(interval))]

    return pf.Clause(
        "joint coverage gain over the identity scale",
        "S7s",
        pf.roles(SCALE_ROLE),
        read,
        candidates,
        target="passed",
        imputation=pf.SUPPORT,
        reads=reads,
    )


def _cell_seed(family: str) -> Callable[[pf.Context, pd.Series], int]:
    return lambda ctx, row: stream_seed(ctx.record, family, str(row["cell"]))


def _paired_rule(
    family: str,
    *,
    positive: tuple[pf.Clause, ...],
    control_ceiling: float,
    gain_floor: float,
    group: str = "pair",
) -> pf.FamilyRule:
    return pf.FamilyRule(
        families=frozenset({family}),
        shared="_paired_cell_verdicts",
        clauses=(
            *positive,
            pf.se_interval_clause(
                "control se ratio under its ceiling",
                which="se_ratio",
                judge=pf.ceiling_judge(lambda ctx: control_ceiling),
                seed=_cell_seed(family),
                applies=pf.roles("control"),
            ),
            pf.coverage_gain_clause(
                "coverage gain",
                floor=gain_floor,
                seed=lambda ctx, row: stream_seed(ctx.record, family, "coverage_gain"),
                applies=pf.roles("positive", "control"),
                group=group,
            ),
        ),
        group=group,
    )


def _overfit_judge(ctx: pf.Context, row: pd.Series, iv: Interval) -> pf.Judged:
    high = ctx.margins.se_ratio_sanity[1]
    return pf.Judged(
        min(iv.low - OVERFIT_SE_FLOOR, high - iv.high),
        _overfit_positive_rule(iv, Interval(0.0, 1.0), ctx.margins),
    )


def _paired_rules() -> tuple[pf.FamilyRule, ...]:
    return (
        _paired_rule(
            "crossfit_overfitting",
            positive=(
                pf.se_interval_clause(
                    "cross-fit se ratio honest",
                    which="se_ratio",
                    judge=_overfit_judge,
                    seed=_cell_seed("crossfit_overfitting"),
                    applies=pf.roles("positive"),
                ),
            ),
            control_ceiling=OVERFIT_SE_CONTROL_CEILING,
            gain_floor=OVERFIT_COVERAGE_GAIN,
        ),
        _paired_rule(
            "clustered_inference",
            positive=(
                pf.se_interval_clause(
                    "se ratio in calibration band",
                    which="se_ratio",
                    judge=pf.band_judge(lambda ctx: ctx.margins.calibration_se_ratio),
                    seed=_cell_seed("clustered_inference"),
                    applies=pf.roles("positive"),
                ),
                pf.proportion_clause(
                    "coverage in calibration band",
                    statistic="S2",
                    judge=pf.band_judge(lambda ctx: ctx.margins.calibration_coverage),
                    applies=pf.roles("positive"),
                ),
            ),
            control_ceiling=CLUSTER_ROBUST_CONTROL_SE_CEILING,
            gain_floor=CLUSTERED_COVERAGE_GAIN,
        ),
    )


def few_cluster_rule(*, shown_only: bool = False, truth_varies: bool = False) -> pf.FamilyRule:
    """The ``few_cluster_reference`` rule; ``shown_only`` is the floor studies' form.

    ``truth_varies`` reads the positive's SE-ratio spread off errors against each draw's truth,
    the spread its standard error estimates when the target varies by draw (a learned rule's
    value; X54 plan 5.7). At a fixed truth the two readings are equal.

    With ``shown_only`` the two SE-ratio clauses' worst cases read what the verdict reads
    (``few_cluster_reference_verdicts(..., shown_only=True)``): the lost count comes from the
    unfiltered cell, then the withheld rows are dropped. A module that passes ``shown_only`` to
    the verdict declares this rule in its ``PROPERTY_RULES``.
    """
    return pf.FamilyRule(
        families=frozenset({FEW_CLUSTER_FAMILY}),
        shared="few_cluster_reference_verdicts",
        clauses=(
            pf.proportion_clause(
                "coverage floor",
                statistic="S2",
                judge=pf.floor_judge(lambda ctx: ctx.margins.coverage_floor),
                applies=pf.roles("positive"),
            ),
            pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
            pf.paired_se_ratio_clause(
                "paired iid/cluster se ratio under its ceiling",
                judge=pf.below_judge(lambda ctx: FEW_CLUSTER_IID_CONTROL_CEILING),
                seed=_cell_seed(FEW_CLUSTER_FAMILY),
                applies=pf.roles("control"),
                shown_only=shown_only,
            ),
            pf.paired_positive_se_clause(
                "paired positive se ratio at most the sanity ceiling",
                judge=pf.ceiling_judge(lambda ctx: ctx.margins.se_ratio_sanity[1]),
                seed=_cell_seed(FEW_CLUSTER_FAMILY),
                applies=pf.roles("control"),
                truth_varies=lambda ctx: truth_varies,
                shown_only=shown_only,
            ),
        ),
    )


def _contraction_ladder(row: pd.Series) -> tuple[str, str, str, tuple[str, ...]]:
    """The ladder, statistic and seed labels of a contraction slope row (:func:`contraction_rates`)."""
    scenario = str(row["cell"]).removeprefix("rate_")
    return CONTRACTION_FAMILY, f"{scenario}_n", "bias", (CONTRACTION_FAMILY, scenario)


def _is_slope(ctx: pf.Context, row: pd.Series) -> bool:
    return str(row["cell"]).startswith("rate_")


def _contraction_rule() -> pf.FamilyRule:
    def floor(ctx: pf.Context) -> float:
        return ctx.margins.coverage_floor

    def rung(role: str) -> pf.Applies:
        return lambda ctx, row: str(row["role"]) == role and not _is_slope(ctx, row)

    def slope(role: str) -> pf.Applies:
        return lambda ctx, row: str(row["role"]) == role and _is_slope(ctx, row)

    return pf.FamilyRule(
        families=frozenset({CONTRACTION_FAMILY}),
        shared="contraction_verdicts",
        clauses=(
            pf.proportion_clause(
                "rung coverage floor",
                statistic="S2",
                judge=pf.floor_judge(floor),
                applies=rung("positive"),
            ),
            pf.proportion_clause(
                "rung coverage below floor",
                statistic="S2",
                judge=pf.below_judge(floor),
                applies=rung("control"),
            ),
            # OQ-6'a: each slope clause is one-sided with no complete-case side (L2).
            pf.rate_slope_clause(
                "bias contracts",
                judge=pf.below_judge(lambda ctx: 0.0),
                ladder=_contraction_ladder,
                applies=slope("positive"),
            ),
            pf.rate_slope_clause(
                "bias does not contract",
                judge=lambda ctx, row, iv: pf.Judged(iv.high, bool(iv.high >= 0.0)),
                ladder=_contraction_ladder,
                applies=slope("control"),
            ),
        ),
    )


# ---- rules a module declares (rev 3 D3'a) ----------------------------------------------------
#
# Each factory below states the rule of a verdict function a module parameterizes, or of a
# verdict the module computes itself in the same shape in several studies.  The module declares
# the result in its ``PROPERTY_RULES`` with the same constants it passes to its verdict code.


def necessity_rule(necessity: Necessity) -> pf.FamilyRule:
    """The rule of :func:`necessity_verdicts` or :func:`alternative_target_necessity_verdicts`.

    Each row's own clause is its S1 bias endpoint.  The family clause is S12, the least
    displacement over labels with each arm's lost values in its survivor range and the scale
    held (rev 3 OQ-6').  A control with a declared alternative truth adds an S1 equivalence to
    that truth, which feeds the row and, through the family group, the joint verdict.

    Parameters
    ----------
    necessity : Necessity
        The declaration the module passes to the verdict function.

    Returns
    -------
    FamilyRule
        The rule, grouped by family.
    """
    clauses: list[pf.Clause] = [
        pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
        pf.bias_clause("bias discriminated", kind="beyond", applies=pf.roles("control")),
        pf.displacement_clause(
            "least displacement over labels",
            column=necessity.column,
            labels=necessity.labels,
            arms=necessity.arms,
            threshold=necessity.threshold,
            truth_varies=necessity.truth_varies,
        ),
    ]
    shared = "necessity_verdicts"
    truths = necessity.alternative_truths
    if truths is not None:

        def alternative(ctx: pf.Context, row: pd.Series) -> float:
            assert truths is not None
            return float(truths[necessity.label_of(str(row["cell"]))])

        clauses.append(
            pf.bias_clause(
                "alternative bias equivalent",
                kind="equivalent",
                applies=pf.roles("control"),
                prefix="alternative_bias",
                truth=alternative,
            )
        )
        shared = "alternative_target_necessity_verdicts"
    return pf.FamilyRule(
        families=frozenset({necessity.family}),
        shared=shared,
        clauses=tuple(clauses),
        group="family",
    )


def necessity_rules(*necessities: Necessity) -> tuple[pf.FamilyRule, ...]:
    """:func:`necessity_rule` of each declaration, one rule per family.

    Parameters
    ----------
    *necessities : Necessity
        The module's declarations.

    Returns
    -------
    tuple of FamilyRule
        One rule per declaration.

    Raises
    ------
    ValueError
        When two declarations name the same family.
    """
    families = [necessity.family for necessity in necessities]
    if len(set(families)) != len(families):
        raise ValueError(f"a necessity family is declared twice: {families}")
    return tuple(necessity_rule(necessity) for necessity in necessities)


def _floor(ctx: pf.Context) -> float:
    return ctx.margins.coverage_floor


def _sanity(ctx: pf.Context) -> tuple[float, float]:
    return ctx.margins.se_ratio_sanity


def accuracy_rule(
    family: str,
    *,
    shared: str,
    floor: float | None = None,
    band: tuple[float, float] | None = None,
) -> pf.FamilyRule:
    """A positive row's bias, coverage floor and SE band; a control row's discriminated bias.

    The rule of ``known_mechanism_accuracy`` (``known_mechanism``, ``known_mechanism_drtmle``,
    ``known_node_mechanisms``), and of ``ordinary_targeting`` and ``treatment_complete_case``
    (``composite_drtmle``) with their declared floor and band.

    Parameters
    ----------
    family : str
        The property family.
    shared : str
        The function that computes the verdict.
    floor : float or None
        The coverage floor; the study's ``coverage_floor`` by default.
    band : tuple of float or None
        The SE-ratio band; the study's ``se_ratio_sanity`` by default.

    Returns
    -------
    FamilyRule
        The rule, grouped by row.
    """
    return pf.FamilyRule(
        families=frozenset({family}),
        shared=shared,
        clauses=(
            pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
            pf.proportion_clause(
                "coverage floor",
                statistic="S2",
                judge=pf.floor_judge(_floor if floor is None else lambda ctx: floor),
                applies=pf.roles("positive"),
            ),
            pf.se_point_clause(
                "se ratio in band",
                band=_sanity if band is None else lambda ctx: band,
                applies=pf.roles("positive"),
            ),
            pf.bias_clause("bias discriminated", kind="beyond", applies=pf.roles("control")),
        ),
    )


def coverage_floor_rule(family: str, *, shared: str) -> pf.FamilyRule:
    """Every row's exact coverage interval at or above the floor (``bootstrap_coverage``).

    Parameters
    ----------
    family : str
        The property family.
    shared : str
        The function that computes the verdict.

    Returns
    -------
    FamilyRule
        The rule, grouped by row.
    """
    return pf.FamilyRule(
        families=frozenset({family}),
        shared=shared,
        clauses=(
            pf.proportion_clause(
                "coverage floor", statistic="S2", judge=pf.floor_judge(_floor), applies=pf.every
            ),
        ),
    )


def requirement_rule(family: str, *, shared: str) -> pf.FamilyRule:
    """A positive row's equivalent bias, a control row's discriminated bias, joint over the family.

    The rule of ``mechanism_requirement`` (``incremental_intervention``).

    Parameters
    ----------
    family : str
        The property family.
    shared : str
        The function that computes the verdict.

    Returns
    -------
    FamilyRule
        The rule, grouped by family.
    """
    return pf.FamilyRule(
        families=frozenset({family}),
        shared=shared,
        clauses=(
            pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
            pf.bias_clause("bias discriminated", kind="beyond", applies=pf.roles("control")),
        ),
        group="family",
    )


def coverage_limit_rule(
    family: str,
    *,
    floor: float | None,
    ceiling: float | None,
    shared: str = "coverage_limit_verdicts",
) -> pf.FamilyRule:
    """The rule of :func:`coverage_limit_verdicts`: S2 by role, joint over the family.

    Parameters
    ----------
    family : str
        The property family.
    floor : float or None
        A positive row's least lower limit, as the verdict reads it.
    ceiling : float or None
        The bound a control row's upper limit falls below, as the verdict reads it.
    shared : str
        The function that computes the verdict.

    Returns
    -------
    FamilyRule
        The rule, grouped by family.
    """
    clauses: list[pf.Clause] = []
    if floor is not None:
        clauses.append(
            pf.proportion_clause(
                "coverage floor",
                statistic="S2",
                judge=pf.floor_judge(lambda ctx: floor),
                applies=pf.roles("positive"),
            )
        )
    if ceiling is not None:
        clauses.append(
            pf.proportion_clause(
                "coverage ceiling",
                statistic="S2",
                judge=pf.below_judge(lambda ctx: ceiling),
                applies=pf.roles("control"),
            )
        )
    return pf.FamilyRule(
        families=frozenset({family}), shared=shared, clauses=tuple(clauses), group="family"
    )


#: The suffix of the full-curve cell of a score necessity family.
FULL_EIF_SUFFIX = "__full_eif"


def score_necessity_rule(
    family: str, *, efficiency_band: tuple[float, float], shared: str
) -> pf.FamilyRule:
    """The full curve's SE-ratio interval inside the efficiency band; the control's below.

    The rule of ``treatment_score_necessity`` (``incremental_intervention``) and
    ``mechanism_term_necessity`` (``longitudinal_incremental``): S5 on the ``se_ratio``
    interval of :func:`~tests.studies.evidence.properties.ratio_intervals`, with the seed
    ``stream_seed(STUDY, family, cell)`` the verdict reads (rev 3 M2), joint over the family.

    Parameters
    ----------
    family : str
        The property family.
    efficiency_band : tuple of float
        The band the full curve's interval must lie inside.
    shared : str
        The function that computes the verdict.

    Returns
    -------
    FamilyRule
        The rule, grouped by family.
    """

    def seed(ctx: pf.Context, row: pd.Series) -> int:
        return stream_seed(ctx.record, family, str(row["cell"]))

    def full(ctx: pf.Context, row: pd.Series) -> bool:
        return str(row["cell"]).endswith(FULL_EIF_SUFFIX)

    def control(ctx: pf.Context, row: pd.Series) -> bool:
        return not full(ctx, row)

    return pf.FamilyRule(
        families=frozenset({family}),
        shared=shared,
        clauses=(
            pf.se_interval_clause(
                "full curve in efficiency band",
                which="se_ratio",
                judge=pf.band_judge(lambda ctx: efficiency_band),
                seed=seed,
                applies=full,
                truth_varies=lambda ctx: False,
            ),
            pf.se_interval_clause(
                "control below calibration band",
                which="se_ratio",
                judge=pf.below_judge(lambda ctx: ctx.margins.calibration_se_ratio[0]),
                seed=seed,
                applies=control,
                truth_varies=lambda ctx: False,
            ),
        ),
        group="family",
    )


GENERATED_DESIGN_FAMILY = "generated_design"


def generated_design_rule(*, group: str, shared: str) -> pf.FamilyRule:
    """Each generated-design cell calibrated on the SE ratio and coverage, joint over its group.

    The rule of ``generated_design`` (``ctmle_oat``, ``multi_arm_ctmle_oat`` and, per label,
    ``ctmle_oat_per_arm``).  The SE-ratio interval's seed is
    ``stream_seed(STUDY, "generated_design", *cell.split("__"))``, the verdict's own.  The
    deficit interval is published and read by no verdict (rev 3 G2).

    Parameters
    ----------
    group : str
        ``family``, or ``label`` where the module declares one group per label.
    shared : str
        The function that computes the verdict.

    Returns
    -------
    FamilyRule
        The rule.
    """

    def seed(ctx: pf.Context, row: pd.Series) -> int:
        return stream_seed(ctx.record, GENERATED_DESIGN_FAMILY, *str(row["cell"]).split("__"))

    return pf.FamilyRule(
        families=frozenset({GENERATED_DESIGN_FAMILY}),
        shared=shared,
        clauses=(
            pf.se_interval_clause(
                "se ratio in calibration band",
                which="se_ratio",
                judge=pf.band_judge(lambda ctx: ctx.margins.calibration_se_ratio),
                seed=seed,
                applies=pf.every,
                truth_varies=lambda ctx: False,
            ),
            pf.proportion_clause(
                "coverage in calibration band",
                statistic="S2",
                judge=pf.band_judge(lambda ctx: ctx.margins.calibration_coverage),
                applies=pf.every,
            ),
        ),
        group=group,
    )


def identity_rule(
    family: str, *, column: str, cells: tuple[str, str], tolerance: float | None, shared: str
) -> pf.FamilyRule:
    """A sup-norm identity between two cells: not accountable (rev 3 section 2, R3-1).

    ``max abs(left - right)`` over replicates is below ``tolerance``, or exactly zero when
    ``tolerance`` is ``None``.  A range fill leaves the supremum unchanged, so a leg would be
    vacuous; any lost replicate of either cell turns every row red.

    Parameters
    ----------
    family : str
        ``natural_course_identity`` or ``static_reduction``.
    column : str
        The summary column the supremum is published in.
    cells : tuple of str
        The two cells the supremum compares.
    tolerance : float or None
        The strict tolerance, or ``None`` for exact equality.
    shared : str
        The function that computes the verdict.

    Returns
    -------
    FamilyRule
        The rule, grouped by family.
    """

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        value = float(row[column])
        if tolerance is None:
            return pf.Judged(-value, bool(value == 0.0))
        return pf.Judged(tolerance - value, bool(value < tolerance))

    return pf.FamilyRule(
        families=frozenset({family}),
        shared=shared,
        clauses=(
            pf.unaccountable_clause(
                "sup-norm identity",
                statistic="sup-norm identity",
                read=read,
                applies=pf.every,
                reads=lambda ctx, row: [(family, cell) for cell in cells],
            ),
        ),
        group="family",
    )


def corrected_mar_rules(
    *,
    both_wrong_floor: Mapping[str, float] | None,
    uncorrected_floor: float,
    correction_ratio: float,
    shared: str,
) -> tuple[pf.FamilyRule, pf.FamilyRule]:
    """The ``corrected_mar_inference`` and ``correction_necessity`` rules (rev 3 section 5.2).

    ``corrected_mar_inference`` is the union rule plus, on a positive row, S2 at the coverage
    floor and S4 inside the sanity band, and, on a control row where the study declares a floor,
    S1f ``max(low, -high) >= floor[prefix]`` on the complete case's side.

    ``correction_necessity``: the initial-score control's S1f ``L >= uncorrected_floor`` is
    accountable.  The closed-score clause, ``U_closed <= ratio * L_initial``, is the fit's own
    numerical success and is not accountable (H2, R3-1).

    Parameters
    ----------
    both_wrong_floor : Mapping or None
        Each control prefix's floor on ``|bias|``; ``None`` where the study declares none.
    uncorrected_floor : float
        The initial score's floor.
    correction_ratio : float
        The closed score's ceiling, as a share of the initial score's lower endpoint.
    shared : str
        The function that computes the verdicts.

    Returns
    -------
    tuple of FamilyRule
        The two rules.
    """
    union = _union_rule()
    clauses = [
        *union.clauses,
        pf.proportion_clause(
            "coverage floor",
            statistic="S2",
            judge=pf.floor_judge(_floor),
            applies=pf.roles("positive"),
        ),
        pf.se_point_clause("se ratio sanity", band=_sanity, applies=pf.roles("positive")),
    ]
    if both_wrong_floor is not None:
        floors = dict(both_wrong_floor)

        def floor_of(ctx: pf.Context, row: pd.Series) -> float:
            return float(floors[str(row["cell"]).split("__", 1)[0]])

        clauses.append(
            pf.bias_clause(
                "bias clears the both-wrong floor",
                kind="beyond",
                applies=pf.roles("control"),
                margin=floor_of,
                strict=False,
                statistic="S1f",
            )
        )
    corrected = pf.FamilyRule(
        families=frozenset({"corrected_mar_inference"}), shared=shared, clauses=tuple(clauses)
    )

    def initial(ctx: pf.Context, row: pd.Series) -> bool:
        return str(row["cell"]).endswith("__initial_score_control")

    def closed(ctx: pf.Context, row: pd.Series) -> bool:
        return str(row["cell"]).endswith("__closed_score")

    def initial_row(ctx: pf.Context, row: pd.Series) -> pd.Series:
        summary = ctx.summary
        selected = summary.loc[
            (summary["property"] == row["property"])
            & summary["cell"].astype(str).str.endswith("__initial_score_control")
        ]
        return selected.iloc[0]

    def closed_read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        ceiling = correction_ratio * float(initial_row(ctx, row)["bias_ci_lower"])
        upper = float(row["bias_ci_upper"])
        return pf.Judged(ceiling - upper, bool(upper <= ceiling))

    def closed_reads(ctx: pf.Context, row: pd.Series) -> list[tuple[str, str]]:
        return [(str(row["property"]), str(initial_row(ctx, row)["cell"]))]

    necessity = pf.FamilyRule(
        families=frozenset({"correction_necessity"}),
        shared=shared,
        clauses=(
            pf.bias_clause(
                "initial score above its floor",
                kind="beyond",
                applies=initial,
                side=lambda ctx, row: 1,
                margin=lambda ctx, row: uncorrected_floor,
                strict=False,
                statistic="S1f",
            ),
            pf.unaccountable_clause(
                "closed score below the initial",
                statistic="numerical success",
                read=closed_read,
                applies=closed,
                reads=closed_reads,
            ),
        ),
    )
    return corrected, necessity


def one_wrong_rule(
    *, predicted_signs: Mapping[str, int], ladders: Mapping[str, tuple[int, ...]]
) -> pf.FamilyRule:
    """The rule of :func:`one_wrong_inference_verdicts` (rev 3 OQ-6'b).

    C: S5 ``L > calibration_se_ratio[1]`` with the seed ``(ONE_WRONG_FAMILY, cell)``, S2 at the
    floor, S1 equivalent.  V: S2 at the floor, S1 equivalent, S4 in the sanity band.  F: S1
    beyond the held ``bias_margin`` on the declared side ``predicted_signs[stem]``, S4 in
    :data:`UNION_MODEL_SE_BAND`.  G: S15 ``L > 0`` over the ladder's smallest and largest rungs,
    each rung's draws from the seed ``(ONE_WRONG_FAMILY, cell, size)``.

    Parameters
    ----------
    predicted_signs : Mapping
        The declared bias sign of each stem.
    ladders : Mapping
        The ladder of each setting.

    Returns
    -------
    FamilyRule
        The rule, grouped by row.
    """

    def kind(*names: str) -> pf.Applies:
        return lambda ctx, row: one_wrong_kind(str(row["cell"])) in names

    def sign(ctx: pf.Context, row: pd.Series) -> int:
        return int(predicted_signs[one_wrong_stem(str(row["cell"]))])

    def rungs(ctx: pf.Context, row: pd.Series) -> tuple[tuple[str, int], tuple[str, int]]:
        setting, estimand, _ = str(row["cell"]).split("__")
        sizes = ladders[setting]
        small, large = sizes[0], sizes[-1]
        return (
            (f"{setting}_n{small}__{estimand}__first_order", small),
            (f"{setting}_n{large}__{estimand}__first_order", large),
        )

    def growth_seed(ctx: pf.Context, row: pd.Series, size: int) -> int:
        return stream_seed(ctx.record, ONE_WRONG_FAMILY, str(row["cell"]), size)

    def draws(ctx: pf.Context, values: np.ndarray, seed: int) -> np.ndarray:
        return standardized_bias_draws(
            values, replicates=ctx.margins.bootstrap_replicates, seed=seed
        )

    return pf.FamilyRule(
        families=frozenset({ONE_WRONG_FAMILY}),
        shared="one_wrong_inference_verdicts",
        clauses=(
            pf.se_interval_clause(
                "se ratio above calibration band",
                which="se_ratio",
                judge=pf.above_judge(lambda ctx: ctx.margins.calibration_se_ratio[1]),
                seed=_cell_seed(ONE_WRONG_FAMILY),
                applies=kind("conservative"),
                truth_varies=lambda ctx: False,
            ),
            pf.proportion_clause(
                "coverage floor",
                statistic="S2",
                judge=pf.floor_judge(_floor),
                applies=kind("conservative", "valid"),
            ),
            pf.bias_clause(
                "bias equivalent", kind="equivalent", applies=kind("conservative", "valid")
            ),
            pf.se_point_clause("se ratio sanity", band=_sanity, applies=kind("valid")),
            pf.bias_clause(
                "bias beyond margin on the predicted side",
                kind="beyond",
                applies=kind("first_order"),
                side=sign,
            ),
            pf.se_point_clause(
                "se ratio in union band",
                band=lambda ctx: UNION_MODEL_SE_BAND,
                applies=kind("first_order"),
            ),
            pf.growth_clause(
                "standardized bias grows",
                rungs=rungs,
                sign=sign,
                seed=growth_seed,
                draws=draws,
                judge=pf.above_judge(lambda ctx: 0.0),
                applies=kind("growth"),
            ),
        ),
    )


#: The shared families' rules.  A module's ``PROPERTY_RULES`` entry for a family takes
#: precedence (rev 3 D3'a).
FAMILY_RULES: tuple[pf.FamilyRule, ...] = (
    _union_rule(),
    _root_n_rule(),
    _rate_rule(),
    *_testing_rules(),
    calibration_rule(efficiency_band=None),
    _simultaneous_rule(),
    *_paired_rules(),
    few_cluster_rule(),
    _contraction_rule(),
)
