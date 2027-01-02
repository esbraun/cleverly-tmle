"""The printed summaries of the inference objects a fit returns (X89, thread T1).

A :class:`~cleverly.inference.ParameterEstimate` (also what ``ratio()`` and ``contrast()``
return), a :class:`~cleverly.inference.WaldTest`, the bootstrap records, the simultaneous
bands and the spread across cross-fitting splits each print the shared summary of
:mod:`cleverly._summary`. Every label and note text comes from its vocabulary, and the
estimates table goes through :func:`~cleverly._summary._estimates.estimates_table`, so a
spread that is not a standard error never prints under that name.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .._inference_status import DEFAULT_POINT_INTERVAL_CLUSTERS, display_status
from .._summary import (
    Cell,
    Detail,
    Note,
    Summary,
    SummarySection,
    SummaryTable,
    count_text,
    decimals_for,
    note,
    number_text,
    pvalue_text,
    short_repr,
    vocabulary,
)
from .._summary._cells import number_cell
from .._support import (
    BINARY_ASSUMPTION,
    BOUNDS_ASSUMPTION,
    CLUSTER_POPULATION,
    POLICY_TIE,
    RULE_CONDITIONS,
    RULE_ONE_TREATMENT,
    RULE_SELECTION,
    UNDECLARED_BOUNDS,
    outcome_conditions,
    support_conditions,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .bootstrap import BootstrapResult
    from .influence import BootstrapSummary, ParameterEstimate, WaldTest
    from .multiplier import SimultaneousBands
    from .results import RepeatSpread


def _df_text(df: float) -> str:
    """Degrees of freedom to two decimals, without trailing zeros: ``5``, ``25.73``."""
    return f"{df:.2f}".rstrip("0").rstrip(".")


def level_text(alpha: float) -> str:
    """The confidence level of a significance level, such as ``"95%"``.

    Parameters
    ----------
    alpha : float
        The significance level.

    Returns
    -------
    str
        The level.
    """
    return f"{(1.0 - float(alpha)) * 100:g}%"


def _listed(words: Sequence[str]) -> str:
    items = list(words)
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def reference_text(reference_df: float | None) -> str:
    """The reference distribution of an interval: normal, or t with its degrees of freedom.

    Parameters
    ----------
    reference_df : float or None
        The degrees of freedom of a t reference, or ``None`` for the normal one.  A whole
        number prints as an integer; the fractional df of a replicate bootstrap prints to one
        decimal.

    Returns
    -------
    str
        The words.
    """
    if reference_df is None:
        return "normal"
    df = float(reference_df)
    return f"t, {int(df) if df.is_integer() else round(df, 1)} df"


def estimate_reference_text(estimate: ParameterEstimate) -> str:
    """The reference of one estimate's interval, in words.

    ``t, 17.5 df, skew-widened`` for the skew-widened t, ``MOVER (range-logit arms)`` for a
    difference built from its two proportions' intervals, and :func:`reference_text`
    otherwise.

    Parameters
    ----------
    estimate : ParameterEstimate
        The estimate.

    Returns
    -------
    str
        The words.
    """
    scale = estimate.interval_scale
    if estimate._static_rr and estimate.reads_skew_t:
        return f"{reference_text(estimate.effective_df)}, skew-widened log risk ratio"
    if estimate.reads_skew_t and estimate.effective_df is not None:
        cause = " (shared rows or strong correlation)" if estimate._difference_arms() else ""
        return f"t, {float(estimate.effective_df):.1f} df, skew-widened{cause}"
    if scale == "mover":
        return "MOVER (range-logit arms)"
    if estimate.n_clusters < estimate.n or estimate.reference_df is not None:
        return reference_text(estimate._capped_reference())
    if (
        estimate.curve_t_reference
        or estimate.leverage is not None
        or estimate.deciding_df is not None
    ) and estimate.effective_df is not None:
        return reference_text(estimate.effective_df)
    return reference_text(None)


def _scale_text(estimate: ParameterEstimate) -> str:
    if estimate.transform is not None:
        return f"transformed ({estimate.transform.name}); interval on that scale"
    return vocabulary.SCALE_WORDS.get(estimate.scale, estimate.scale)


# ----------------------------------------------------------------- one estimate


def estimate_summary(estimate: ParameterEstimate, detail: Detail) -> Summary:
    """The summary of one estimate.

    Parameters
    ----------
    estimate : ParameterEstimate
        The estimate.
    detail : {"short", "full"}
        ``"full"`` adds a Settings section.

    Returns
    -------
    Summary
        The summary.
    """
    from .._summary._estimates import additional_support_reason, estimates_table
    from .influence import bootstrap_is_diagnostic

    # A binary outcome takes the skew-widened t only when the estimate declares it, and its curve
    # is then skewed by a large weight or an uncommon outcome as much as by an extreme one.
    table, notes = estimates_table(
        {estimate.name: estimate},
        level=1.0 - estimate.alpha,
        skew_cause=vocabulary.DOSE_SKEW_CAUSE
        if estimate.skew_interval and estimate._contrast is None
        else "a skewed outcome",
    )
    header: list[tuple[str, str]] = [
        (vocabulary.ESTIMAND, estimate.name),
        (vocabulary.SCALE, _scale_text(estimate)),
        (vocabulary.REFERENCE, estimate_reference_text(estimate)),
        (vocabulary.ROWS, count_text(estimate.n)),
    ]
    if estimate.n_clusters != estimate.n:
        header.append((vocabulary.CLUSTERS, count_text(estimate.n_clusters)))
    if (
        estimate.bootstrap is not None
        and estimate.bootstrap.support.label == vocabulary.EXPERIMENTAL
    ):
        notes.append(
            note(
                "bootstrap_experimental",
                vocabulary.NOTE_TEXTS["bootstrap_experimental"].format(names=estimate.name)
                + " "
                + additional_support_reason(
                    estimate.bootstrap.support.reason, estimate.support.reason
                ),
            )
        )
    sections: list[SummarySection] = []
    if detail == "full":
        level = level_text(estimate.alpha)
        null = 1 if estimate.scale == "ratio" else 0
        if math.isfinite(estimate._reported_pvalue()):
            test = f"the p-value tests the null value {null}"
        else:
            test = "this scale has no default test; wald_test(null=...) gives one"
        lines = [f"The interval is at the {level} level; {test}."]
        summary = estimate.bootstrap
        if summary is not None:
            decimals = decimals_for([summary.std_error])
            low, high = summary.ci
            kind = vocabulary.BOOTSTRAP_INTERVAL_WORDS[summary.interval]
            limits = f"[{number_text(low, decimals)}, {number_text(high, decimals)}]"
            spread = number_text(summary.std_error, decimals)
            if bootstrap_is_diagnostic(estimate):
                lines.append(
                    f"Bootstrap SD (diagnostic) {spread}; {kind} range (diagnostic) {limits}, "
                    f"from {count_text(summary.n_replicates)} replicates."
                )
            else:
                lines.append(
                    f"Bootstrap SE {spread}; {kind} {level} CI {limits}, from "
                    f"{count_text(summary.n_replicates)} replicates."
                )
        if estimate.support.label == vocabulary.EXPERIMENTAL and (
            reason := additional_support_reason(estimate.support.reason)
        ):
            lines.append(f"Why {estimate.name} is experimental: {reason}")
        sections.append(SummarySection(vocabulary.SECTION_SETTINGS, tuple(lines)))
    return Summary.build(
        title=vocabulary.ESTIMATE_ONE_TITLE.format(name=estimate.name),
        header=header,
        tables=[table],
        notes=notes,
        sections=sections,
    )


_CONDITION_MARKS = {
    BINARY_ASSUMPTION: "binary only",
    BOUNDS_ASSUMPTION: "true bounds",
    UNDECLARED_BOUNDS: "rare costs",
    CLUSTER_POPULATION: "see cluster note",
    POLICY_TIE: "see policy note",
    RULE_SELECTION: "one-sided rule",
    RULE_ONE_TREATMENT: "one treatment for all",
}


def estimate_repr(estimate: ParameterEstimate) -> str:
    """The one-line repr of an estimate.

    Parameters
    ----------
    estimate : ParameterEstimate
        The estimate.

    Returns
    -------
    str
        For example ``ParameterEstimate(ate=1.513, 95% CI [1.422, 1.604], n=2000)``.
    """
    facts: list[tuple[str, Any]] = []
    if display_status(estimate.inference) == "influence_curve":
        decimals = decimals_for([estimate.std_error])
        low, high = estimate.ci
        facts.append((estimate.name, number_text(estimate.psi, decimals)))
        facts.append(
            (
                "",
                f"{level_text(estimate.alpha)} CI "
                f"[{number_text(low, decimals)}, {number_text(high, decimals)}]",
            )
        )
    else:
        decimals = decimals_for([estimate.plugin_std_error])
        facts.append((estimate.name, f"{number_text(estimate.psi, decimals)} (no interval)"))
    mark = (
        [("", vocabulary.EXPERIMENTAL)] if estimate.support.label == vocabulary.EXPERIMENTAL else []
    )
    marks = [("", _CONDITION_MARKS[text]) for text in support_conditions(estimate.support.reason)]
    # A long name drops the row count, then the marks of the standing conditions, then the
    # interval. The experimental mark always stays: the summary states every condition.
    for kept in (
        [*facts, *mark, *marks, ("n", estimate.n)],
        [*facts, *mark, *marks],
        [*facts, *mark],
        [facts[0], *mark],
    ):
        text = short_repr("ParameterEstimate", kept)
        if not text.endswith("...)"):
            return text
    return text


# ----------------------------------------------------------------- a Wald test


def wald_summary(test: WaldTest, detail: Detail) -> Summary:
    """The summary of a Wald test.

    Parameters
    ----------
    test : WaldTest
        The test.
    detail : {"short", "full"}
        ``"full"`` adds a Settings section.

    Returns
    -------
    Summary
        The summary.
    """
    on_scale = _test_scale(test)
    header = [
        (vocabulary.ESTIMAND, test.name),
        (vocabulary.NULL_VALUE, f"{test.null:g}"),
        (
            vocabulary.SCALE,
            f"transformed ({test.transform}); test on that scale"
            if test.transform is not None
            else vocabulary.SCALE_WORDS.get(test.scale, test.scale),
        ),
        (
            vocabulary.REFERENCE,
            {
                "mover": "MOVER (range-logit arms), inverted",
                "skew_t": "skew-widened t, inverted",
                "log_skew_t": (
                    f"{reference_text(test.reference_df)}, skew-widened log risk ratio, inverted"
                    if test._static_rr
                    else "skew-widened t, inverted"
                ),
            }.get(
                test.interval_scale,
                "skew-widened t, inverted"
                if test.interval_scale.endswith("_skew_t")
                else reference_text(test.reference_df),
            ),
        ),
    ]
    table = SummaryTable(
        ("", vocabulary.STATISTIC, vocabulary.P_VALUE),
        (
            (
                Cell(test.name, test.name),
                number_cell(test.statistic, 3),
                Cell(float(test.pvalue), pvalue_text(test.pvalue)),
            ),
        ),
    )
    notes: list[Note] = []
    if on_scale is not None:
        notes.append(note("null_scale", vocabulary.NOTE_TEXTS["null_scale"].format(scale=on_scale)))
    sections: list[SummarySection] = []
    if detail == "full":
        reference = (
            "the normal distribution"
            if test.reference_df is None
            else f"a t distribution with {_df_text(test.reference_df)} degrees of freedom"
        )
        if test.interval_scale in ("mover", "skew_t") or test.interval_scale.endswith("_skew_t"):
            lines = [
                "The interval is not symmetric about the estimate, so the p-value inverts it: "
                "it is the largest significance level at which the interval still holds the null "
                "value, and the statistic is the normal quantile of that p-value, signed as the "
                "estimate minus the null value.",
            ]
        else:
            lines = [
                "The statistic is the estimate minus the null value, divided by the std. "
                "error, on the scale the interval is built on; the p-value is two-sided, from "
                f"{reference}.",
            ]
        if on_scale is not None:
            lines.append(f"The null value on that scale: {test.null_inference_value:.4g}.")
        sections.append(SummarySection(vocabulary.SECTION_SETTINGS, tuple(lines)))
    return Summary.build(
        title=vocabulary.WALD_TITLE.format(name=test.name),
        header=header,
        tables=[table],
        notes=notes,
        sections=sections,
    )


def _test_scale(test: WaldTest) -> str | None:
    """The scale the test is computed on, when it is not the scale of the estimate."""
    if test.transform is not None:
        return f"transformed ({test.transform})"
    if test.scale == "ratio":
        return "log"
    if test.interval_scale == "range_logit":
        return "log-odds"
    return None


def wald_repr(test: WaldTest) -> str:
    """The one-line repr of a Wald test.

    Parameters
    ----------
    test : WaldTest
        The test.

    Returns
    -------
    str
        For example ``WaldTest(ate, null=0, statistic=32.8, p-value=<0.0001)``.
    """
    return short_repr(
        "WaldTest",
        [
            ("", test.name),
            ("null", f"{test.null:g}"),
            ("statistic", f"{test.statistic:.3g}"),
            ("p-value", pvalue_text(test.pvalue)),
        ],
    )


# ----------------------------------------------------------------- bootstrap records


def _replicate_table(rows: Sequence[tuple[str, Any]]) -> SummaryTable:
    """One row per name: usable replicates, their mean, SD, smallest and largest."""
    finite = {name: [float(v) for v in draws if math.isfinite(float(v))] for name, draws in rows}
    sds = [_sd(values) for values in finite.values()]
    decimals = decimals_for(sds)
    cells = []
    for (name, _), values, sd in zip(rows, finite.values(), sds, strict=True):
        mean = sum(values) / len(values) if values else math.nan
        smallest = min(values) if values else math.nan
        largest = max(values) if values else math.nan
        cells.append(
            (
                Cell(name, name),
                Cell(len(values), count_text(len(values))),
                number_cell(mean, decimals),
                number_cell(sd, decimals),
                number_cell(smallest, decimals),
                number_cell(largest, decimals),
            )
        )
    words = vocabulary.REPLICATE_COLUMNS
    return SummaryTable(
        ("", words["usable"], words["mean"], words["sd"], words["smallest"], words["largest"]),
        tuple(cells),
    )


def _sd(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.nan
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def replicate_rows(bootstrap: BootstrapResult) -> dict[str, Any]:
    """The columns of :meth:`BootstrapResult.to_frame`.

    Parameters
    ----------
    bootstrap : BootstrapResult
        The replicates.

    Returns
    -------
    dict of str to list
        ``estimand``, ``n_replicates``, ``mean``, ``sd``, ``min`` and ``max``.
    """
    table = _replicate_table(list(bootstrap.draws.items()))
    columns = ("estimand", "n_replicates", "mean", "sd", "min", "max")
    return {name: [row[index].value for row in table.rows] for index, name in enumerate(columns)}


def _unit(bootstrap: BootstrapResult) -> str:
    return vocabulary.RESAMPLING_WORDS.get(bootstrap.resampling, bootstrap.resampling)


def _failed_note(failed: int, requested: int) -> Note:
    return note(
        "bootstrap_failed",
        vocabulary.NOTE_TEXTS["bootstrap_failed"].format(
            failed=count_text(failed), requested=count_text(requested)
        ),
    )


def _withheld_note(reason: str) -> Note:
    return note(
        "bootstrap_withheld", vocabulary.NOTE_TEXTS["bootstrap_withheld"].format(reason=reason)
    )


def bootstrap_result_summary(bootstrap: BootstrapResult, detail: Detail) -> Summary:
    """The summary of the full-refit bootstrap replicates.

    Parameters
    ----------
    bootstrap : BootstrapResult
        The replicates.
    detail : {"short", "full"}
        ``"full"`` adds a Settings section.

    Returns
    -------
    Summary
        The summary. It prints no interval: the replicates alone do not say whether the
        fit supplies inference.
    """
    header = [
        (vocabulary.RESAMPLING, _unit(bootstrap)),
        (vocabulary.REPLICATES, count_text(bootstrap.n_requested)),
        (vocabulary.FAILED, count_text(bootstrap.n_failed)),
    ]
    notes = [note("bootstrap_describes", vocabulary.NOTE_TEXTS["bootstrap_describes"])]
    if bootstrap.n_failed:
        notes.append(_failed_note(bootstrap.n_failed, bootstrap.n_requested))
    if bootstrap.withheld_reason is not None:
        notes.append(_withheld_note(bootstrap.withheld_reason))
    elif bootstrap.n_unidentified:
        notes.append(
            note(
                "bootstrap_unidentified",
                vocabulary.NOTE_TEXTS["bootstrap_unidentified"].format(
                    count=count_text(bootstrap.n_unidentified),
                    requested=count_text(bootstrap.n_requested),
                ),
            )
        )
    sections: list[SummarySection] = []
    if detail == "full":
        sections.append(
            SummarySection(
                vocabulary.SECTION_SETTINGS,
                (
                    "Each replicate refits the whole estimator on a resample of the "
                    f"{_unit(bootstrap)}, drawn with replacement.",
                ),
            )
        )
    return Summary.build(
        title=vocabulary.BOOTSTRAP_TITLE,
        header=header,
        tables=[_replicate_table(list(bootstrap.draws.items()))],
        notes=notes,
        sections=sections,
    )


def bootstrap_summary_summary(summary: BootstrapSummary, detail: Detail) -> Summary:
    """The summary of one estimate's bootstrap interval.

    Parameters
    ----------
    summary : BootstrapSummary
        The interval record.
    detail : {"short", "full"}
        ``"full"`` adds a Settings section.

    Returns
    -------
    Summary
        The summary. A range the fit declares a diagnostic prints under diagnostic
        labels; otherwise the fitted result's summary says whether it is a confidence
        interval.
    """
    kind = vocabulary.BOOTSTRAP_INTERVAL_WORDS[summary.interval]
    decimals = decimals_for([summary.std_error])
    low, high = summary.ci
    diagnostic = summary.diagnostic or summary.below_floor
    limits = f"{kind} range" if diagnostic else kind
    suffix = " (diagnostic)" if diagnostic else ""
    table = SummaryTable(
        (
            "",
            vocabulary.REPLICATE_COLUMNS["sd"],
            f"{limits} lower{suffix}",
            f"{limits} upper{suffix}",
        ),
        (
            (
                Cell(vocabulary.REPLICATES_ROW, vocabulary.REPLICATES_ROW),
                number_cell(summary.std_error, decimals),
                number_cell(low, decimals),
                number_cell(high, decimals),
            ),
        ),
    )
    from .._summary._estimates import additional_support_reason

    requested = summary.n_requested
    header = [
        (vocabulary.INTERVAL, kind),
        (vocabulary.REPLICATES, count_text(requested)),
        (vocabulary.USABLE_REPLICATES, count_text(summary.n_replicates)),
        (vocabulary.FAILED, count_text(summary.n_failed_refits)),
        (vocabulary.INTERVAL_LEVEL, f"{summary.level * 100:g}%"),
    ]
    if diagnostic:
        if summary.withheld:
            reason = "withheld"
        elif summary.below_floor:
            reason = "below_floor"
        elif summary.hidden_variance:
            reason = "hidden_variance"
        elif summary.boundary_node:
            reason = "boundary_node"
        else:
            reason = "declared"
        notes = [
            note(
                "bootstrap_diagnostic",
                vocabulary.BOOTSTRAP_DIAGNOSTIC[reason].format(
                    names="this row",
                    clusters=summary.cluster_floor or DEFAULT_POINT_INTERVAL_CLUSTERS,
                ),
            )
        ]
    else:
        notes = [note("bootstrap_describes", vocabulary.NOTE_TEXTS["bootstrap_describes_one"])]
    if summary.n_failed_refits:
        notes.append(_failed_note(summary.n_failed_refits, requested))
    if summary.withheld_reason is not None:
        notes.append(_withheld_note(summary.withheld_reason))
    if conditions := outcome_conditions(summary.support.reason):
        notes.append(note("outcome_assumption", " ".join(conditions)))
    if CLUSTER_POPULATION in summary.support.reason:
        notes.append(note("cluster_population", CLUSTER_POPULATION))
    if POLICY_TIE in summary.support.reason:
        notes.append(note("policy_tie", POLICY_TIE))
    notes += [
        note(c, text) for text, c in RULE_CONDITIONS.items() if text in summary.support.reason
    ]
    if summary.support.label == vocabulary.EXPERIMENTAL:
        notes.append(
            note(
                "bootstrap_experimental",
                vocabulary.NOTE_TEXTS["bootstrap_experimental"].format(names="this row")
                + " "
                + additional_support_reason(summary.support.reason),
            )
        )
    sections: list[SummarySection] = []
    if detail == "full":
        lines = [
            f"One-sided limits: lower {number_text(summary.ci_one_sided_lower, decimals)}, "
            f"upper {number_text(summary.ci_one_sided_upper, decimals)}."
        ]
        if (
            summary.interval == "bca"
            and summary.z0 is not None
            and summary.acceleration is not None
        ):
            lines.append(
                f"Bias correction {summary.z0:.3g} and acceleration {summary.acceleration:.3g}."
            )
        sections.append(SummarySection(vocabulary.SECTION_SETTINGS, tuple(lines)))
    return Summary.build(
        title=vocabulary.BOOTSTRAP_INTERVAL_TITLE,
        header=header,
        tables=[table],
        notes=notes,
        sections=sections,
    )


def bootstrap_summary_repr(summary: BootstrapSummary) -> str:
    """The one-line repr of one estimate's bootstrap interval.

    Parameters
    ----------
    summary : BootstrapSummary
        The interval record.

    Returns
    -------
    str
        For example ``BootstrapSummary(sd=0.046, percentile [1.42, 1.60], replicates=200)``.
    """
    if summary.interval == "percentile" and summary.support.label == vocabulary.EXPERIMENTAL:
        details = [
            ("", f"experimental percentile {summary.level * 100:.16g}%"),
            ("", f"{summary.n_replicates} usable of {summary.n_requested} requested"),
        ]
        if summary.diagnostic or summary.below_floor:
            details.append(("", "diagnostic"))
        if summary._measured is not None:
            count, alpha = summary._measured
            details.append(("", f"study {count} at {level_text(alpha)}"))
        else:
            details.append(("", "see summary()"))
        return short_repr("BootstrapSummary", details)
    decimals = decimals_for([summary.std_error])
    low, high = summary.ci
    facts: list[tuple[str, Any]] = [
        ("sd", number_text(summary.std_error, decimals)),
        (
            "",
            f"{vocabulary.BOOTSTRAP_INTERVAL_WORDS[summary.interval]} "
            f"[{number_text(low, decimals)}, {number_text(high, decimals)}]",
        ),
        ("replicates", summary.n_replicates),
    ]
    if summary.diagnostic or summary.below_floor:
        facts.append(("", "diagnostic"))
    if summary.support.label == vocabulary.EXPERIMENTAL:
        facts.append(("", vocabulary.EXPERIMENTAL))
    return short_repr("BootstrapSummary", facts)


# ----------------------------------------------------------------- simultaneous bands


def bands_summary(bands: SimultaneousBands, detail: Detail) -> Summary:
    """The summary of joint confidence bands.

    Parameters
    ----------
    bands : SimultaneousBands
        The bands.
    detail : {"short", "full"}
        ``"full"`` adds a Settings section.

    Returns
    -------
    Summary
        The summary.
    """
    from .._summary._estimates import band_coverage_note

    level = level_text(bands.alpha)
    widths = [
        (high - low) / (2.0 * bands.critical_value)
        for low, high in bands.bands.values()
        if bands.critical_value > 0
    ]
    decimals = decimals_for(widths)
    t_reference = bands.reference == "t"
    rows = tuple(
        (
            Cell(name, name),
            number_cell(low, decimals),
            number_cell(high, decimals),
            *((band_df_cell(bands.reference_df[name]),) if t_reference else ()),
        )
        for name, (low, high) in bands.bands.items()
    )
    columns = ("", vocabulary.LOWER, vocabulary.UPPER, *((vocabulary.DF,) if t_reference else ()))
    table = SummaryTable(columns, rows)
    header = [
        (vocabulary.CRITICAL_VALUE, f"{bands.critical_value:.3f}"),
        (vocabulary.ESTIMANDS_COVERED, count_text(len(bands.bands))),
        (vocabulary.MULTIPLIER_DRAWS, count_text(bands.n_replicates)),
        (vocabulary.MULTIPLIER_KIND, bands.kind),
    ]
    if t_reference:
        header.append((vocabulary.REFERENCE, vocabulary.BAND_REFERENCE_NAMES["t"]))
    sentences = [band_coverage_note(bands.support, len(bands.bands), level)]
    if t_reference:
        sentences.append(vocabulary.NOTE_TEXTS["bands_t_reference"])
    notes = [note("simultaneous_bands", " ".join(sentences))]
    if conditions := outcome_conditions(bands.support.reason):
        notes.append(note("outcome_assumption", " ".join(conditions)))
    if CLUSTER_POPULATION in bands.support.reason:
        notes.append(note("cluster_population", CLUSTER_POPULATION))
    notes += [note(c, text) for text, c in RULE_CONDITIONS.items() if text in bands.support.reason]
    sections: list[SummarySection] = []
    if detail == "full":
        lines = [
            f"Each band is built as the row's interval is, with {bands.critical_value:.3f} "
            f"standard errors in place of the {bands.pointwise_critical_value:.3f} one "
            "interval alone uses.",
        ]
        if bands.draw_critical_values:
            lines.append(
                "The critical value is the median over "
                f"{count_text(len(bands.draw_critical_values))} splits into folds."
            )
        sections.append(SummarySection(vocabulary.SECTION_SETTINGS, tuple(lines)))
    return Summary.build(
        title=vocabulary.BANDS_TITLE.format(level=level),
        header=header,
        tables=[table],
        notes=notes,
        sections=sections,
    )


def band_df_cell(value: float) -> Cell:
    """The ``df`` cell of one estimand of a ``"t"`` band: its degrees of freedom.

    Parameters
    ----------
    value : float
        The band's :math:`\\nu_j`, ``inf`` for a zero curve.

    Returns
    -------
    Cell
        The number to one decimal, ``"5 (floor)"`` where :data:`BAND_DF_FLOOR` raised it, or
        ``"inf"``.
    """
    from .multiplier import BAND_DF_FLOOR

    if not math.isfinite(value):
        return Cell(value, "inf")
    if value <= BAND_DF_FLOOR:
        return Cell(value, vocabulary.BAND_DF_FLOOR_TEXT.format(floor=f"{BAND_DF_FLOOR:g}"))
    return Cell(value, f"{value:.1f}")


def bands_repr(bands: SimultaneousBands) -> str:
    """The one-line repr of joint confidence bands.

    Parameters
    ----------
    bands : SimultaneousBands
        The bands.

    Returns
    -------
    str
        For example ``SimultaneousBands(rows=5, level=95%, critical value=2.31)``.
    """
    facts: list[tuple[str, Any]] = [
        ("rows", len(bands.bands)),
        ("level", level_text(bands.alpha)),
        ("critical value", f"{bands.critical_value:.3f}"),
    ]
    if bands.support.label == vocabulary.EXPERIMENTAL:
        facts.append(("", vocabulary.EXPERIMENTAL))
    return short_repr("SimultaneousBands", facts)


# ----------------------------------------------------------------- spread across splits


def spread_summary(spread: RepeatSpread, detail: Detail) -> Summary:
    """The summary of the spread of each estimate across cross-fitting splits.

    Parameters
    ----------
    spread : RepeatSpread
        The spreads.
    detail : {"short", "full"}
        ``"full"`` adds a Settings section.

    Returns
    -------
    Summary
        The summary.
    """
    names = list(spread)
    every = all(spread.inferential[name] for name in names)
    none = not any(spread.inferential[name] for name in names)
    se_label = vocabulary.SPREAD_PLUGIN_SE if none else vocabulary.SPREAD_LABELS["std_err"]
    ratio_label = vocabulary.SPREAD_RATIO_PLUGIN if none else vocabulary.SPREAD_RATIO
    compared = {
        name: spread.std_errors[name] if (none or spread.inferential[name]) else math.nan
        for name in names
    }
    decimals = decimals_for([*spread.values(), *compared.values()])
    rows = []
    for name in names:
        value, against = spread[name], compared[name]
        ratio = (
            value / against
            if math.isfinite(value) and math.isfinite(against) and against > 0
            else math.nan
        )
        rows.append(
            (
                Cell(name, name),
                number_cell(value, decimals),
                number_cell(against, decimals),
                number_cell(ratio, 2),
                Cell(spread.scales[name], spread.scales[name]),
            )
        )
    table = SummaryTable(
        ("", vocabulary.SPREAD_DIAGNOSTIC, se_label, ratio_label, vocabulary.SCALE.lower()),
        tuple(rows),
    )
    notes = [
        note(
            "split_spread",
            vocabulary.NOTE_TEXTS["split_spread"].format(
                repeats=count_text(spread.n_repeats),
                tail=vocabulary.SPLIT_SPREAD_TAILS[
                    "withheld"
                    if none
                    else "inference_mean"
                    if spread.aggregate == "mean"
                    else "inference"
                ],
            ),
        )
    ]
    missing = [name for name in names if not math.isfinite(spread[name])]
    if missing:
        notes.append(
            note(
                "spread_missing",
                vocabulary.NOTE_TEXTS["spread_missing"].format(
                    names=_listed(missing), verb="has" if len(missing) == 1 else "have"
                ),
            )
        )
    if not every and not none:
        withheld = [name for name in names if not spread.inferential[name]]
        notes.append(
            note(
                "no_inference",
                vocabulary.NOTE_TEXTS["spread_withheld"].format(names=_listed(withheld)),
            )
        )
    sections: list[SummarySection] = []
    if detail == "full":
        sections.append(
            SummarySection(
                vocabulary.SECTION_SETTINGS,
                (
                    "A ratio's spread is taken on the log scale, the scale its std. error is "
                    "on, so the two columns compare like with like.",
                ),
            )
        )
    return Summary.build(
        title=vocabulary.SPREAD_TITLE,
        header=[(vocabulary.SPLITS, count_text(spread.n_repeats))],
        tables=[table],
        notes=notes,
        sections=sections,
    )


def spread_repr(spread: Mapping[str, float], n_repeats: int) -> str:
    """The one-line repr of the spread across splits.

    Parameters
    ----------
    spread : mapping of str to float
        The spreads.
    n_repeats : int
        The number of splits.

    Returns
    -------
    str
        For example ``RepeatSpread(ate=0.0065, ey1=0.0041, +3 more, splits=3)``.
    """
    items = list(spread.items())
    facts: list[tuple[str, Any]] = [(name, f"{value:.3g}") for name, value in items[:2]]
    if len(items) > 2:
        facts.append(("", f"+{len(items) - 2} more"))
    facts.append(("splits", n_repeats))
    return short_repr("RepeatSpread", facts)
