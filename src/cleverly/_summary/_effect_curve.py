"""The printed report of an :class:`~cleverly.effect_curves.EffectCurveResult`."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._inference_status import FEW_CLUSTER_THRESHOLD, FEW_DECIDING_UNITS_STATUS, status_record
from .._support import CLUSTER_POPULATION, combine_support
from . import Cell, Note, Summary, SummarySection, SummaryTable, check_detail, note, vocabulary
from ._estimates import cluster_population_note, reason_kind
from ._render import count_text, decimals_for, number_text, share_text

__all__ = ["effect_curve_summary", "score_assessment_summary"]

_QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)


def _modifier_text(modifiers: Any) -> str:
    parts = []
    for column in modifiers.columns:
        domain = modifiers.domain(column)
        levels = modifiers.levels_of(column)
        if domain is not None:
            parts.append(f"{column} on [{domain[0]:g}, {domain[1]:g}]")
        elif levels is not None:
            parts.append(f"{column} in {{{', '.join(str(level) for level in levels)}}}")
        else:
            parts.append(column)
    return "; ".join(parts)


def band_coverage(band: Any, *, unmeasured: str = vocabulary.CURVE_BAND_UNMEASURED) -> str:
    """The sentence on a curve band's joint coverage, from the band's own support.

    The summary's ``curve_band`` note and the band note of ``curve.plot()`` both read it, so
    the two agree on the label.  A band built outside a fit carries no support and reads as
    unmeasured.

    Parameters
    ----------
    band : SimultaneousBand
        The curve's band.
    unmeasured : str
        The template for a band no registered study measured; the figure passes its own,
        since it prints no status line.

    Returns
    -------
    str
        The measured or unmeasured sentence, filled with the band's multipliers and draws.
    """
    support = band.support
    measured = support is not None and support.label == "supported"
    template = vocabulary.CURVE_BAND_MEASURED if measured else unmeasured
    return template.format(kind=band.kind, draws=count_text(int(band.n_replicates)))


def few_units_text(names: str, *, clustered: bool) -> str:
    """The sentences on what fewer than 40 rows or clusters decide.

    Parameters
    ----------
    names : str
        What they decide, as the subject of the sentence.
    clustered : bool
        Whether the units are clusters.

    Returns
    -------
    str
        The sentences.
    """
    return vocabulary.NOTE_TEXTS["curve_few_units"].format(
        threshold=FEW_CLUSTER_THRESHOLD, units="clusters" if clustered else "rows", names=names
    )


def coefficients_by_count(curve: Any) -> tuple[list[str], list[str]]:
    """The terms of a projection curve that few rows or clusters decide, and the withheld ones.

    Parameters
    ----------
    curve : ProjectionCurve
        The curve.

    Returns
    -------
    tuple of list of str
        The terms with an interval that reads their own small count, then the terms without one.
        A curve below the cluster threshold of its whole design names no term in the first list,
        because every estimate reads a t reference there.
    """
    read = curve._references(np.eye(len(curve.terms)))
    thin = np.isfinite(read.df) & ~read.withheld & (curve.reference_df is None)
    return (
        [term for term, few in zip(curve.terms, thin, strict=True) if few],
        [term for term, gone in zip(curve.terms, read.withheld, strict=True) if gone],
    )


def configuration_reason(result: Any) -> str:
    """Why the curve is experimental, apart from coefficients that few units decide.

    Parameters
    ----------
    result : EffectCurveResult
        A projection curve.

    Returns
    -------
    str
        The sentence, or ``""`` when only the counts of its coefficients or grid points make the
        curve experimental.
    """
    if result.status != "experimental":
        return ""
    curve = result.model
    reason = result.status_reason
    thin, withheld = coefficients_by_count(curve)
    if thin or withheld or result.band_reason:
        if len(thin) + len(withheld) == len(curve.terms) or not curve.supports:
            if reason_kind(reason) != "no_row":
                return ""
            # No study covers the fit, so more rows alone would not make it supported.
            return vocabulary.EXPERIMENTAL_REASONS["no_row"].format(names="the curve")
        dense = combine_support(curve.supports)
        if dense.label != "experimental":
            return ""
        reason = dense.reason
    return vocabulary.EXPERIMENTAL_REASONS[reason_kind(reason)].format(names="the curve")


def coefficient_count_notes(result: Any) -> list[Note]:
    """The notes on the coefficients of a curve that few rows or clusters decide.

    Parameters
    ----------
    result : EffectCurveResult
        A projection curve.

    Returns
    -------
    list of Note
        One note on the coefficients with an interval and one on those without.
    """
    curve = result.model
    thin, withheld = coefficients_by_count(curve)
    notes = []
    if thin:
        text = few_units_text(_listed(thin), clustered=curve.cluster is not None)
        notes.append(note("curve_few_units", text))
    if withheld:
        reason = status_record(FEW_DECIDING_UNITS_STATUS).plain_reason
        notes.append(
            note(
                "curve_withheld",
                vocabulary.NOTE_TEXTS["curve_withheld"].format(
                    names=_listed(withheld), reason=reason
                ),
            )
        )
    return notes


def _listed(terms: list[str]) -> str:
    """Terms as the object of a sentence."""
    word = "the coefficient of" if len(terms) == 1 else "the coefficients of"
    return f"{word} {', '.join(terms)}"


def effect_curve_summary(result: Any, *, detail: str = "short") -> Summary:
    """Build the summary of an effect curve.

    Parameters
    ----------
    result : EffectCurveResult
        The fitted curve.
    detail : {"short", "full"}
        ``"full"`` adds the band over the declared grid, when there is one.

    Returns
    -------
    Summary
        The report.
    """
    detail = check_detail(detail)
    if result.fitted_method == "ep":
        return _ep_summary(result, detail=detail)
    curve = result.model
    scale = "difference (CATE)" if result.scale == "difference" else "log ratio (log CRR)"
    header = [
        (vocabulary.QUESTION, _curve_question(result)),
        (vocabulary.MODIFIERS, _modifier_text(result.modifiers)),
        (vocabulary.CURVE_SCALE, scale),
        (vocabulary.METHOD, "projection TMLE"),
        (vocabulary.BASIS, f"{count_text(len(curve.terms))} terms, fixed before the fit"),
        (vocabulary.ROWS, count_text(int(result.in_sample.size))),
        (vocabulary.CURVE_STATUS, result.status),
    ]
    spread = np.quantile(result.in_sample, _QUANTILES)
    places = decimals_for(np.abs(spread))
    quantiles = SummaryTable(
        ("quantile", "prediction"),
        tuple(
            (Cell(q, f"{q:.2f}"), Cell(float(value), number_text(float(value), places)))
            for q, value in zip(_QUANTILES, spread, strict=True)
        ),
        title="In-sample predictions",
    )
    se = np.sqrt(np.diag(curve.covariance))
    withheld = coefficients_by_count(curve)[1]
    coefficients = SummaryTable(
        ("term", "coefficient", "std err"),
        tuple(
            (
                Cell(term, term),
                Cell(float(b), number_text(float(b), places)),
                Cell(None, "-")
                if term in withheld
                else Cell(float(e), number_text(float(e), places)),
            )
            for term, b, e in zip(curve.terms, curve.beta, se, strict=True)
        ),
        title="Coefficients",
    )
    notes = [
        note(
            "projection_target",
            vocabulary.NOTE_TEXTS["projection_target"].format(target=result.target_sentence),
        )
    ]
    if CLUSTER_POPULATION in result.status_reason:
        notes.append(note("cluster_population", CLUSTER_POPULATION))
    if reason := configuration_reason(result):
        notes.append(
            note(
                "curve_experimental",
                vocabulary.NOTE_TEXTS["curve_experimental"].format(reason=reason),
            )
        )
    notes.extend(coefficient_count_notes(result))
    if result.outside_share > 0:
        notes.append(
            note(
                "curve_outside_range",
                vocabulary.NOTE_TEXTS["curve_outside_range"].format(
                    share=share_text(result.outside_share),
                    width=f"{result.upper_bound - result.lower_bound:g}",
                ),
            )
        )
    sections: list[SummarySection] = []
    if result.band_reason:
        notes.append(note("curve_no_band", result.band_reason))
    if result.band is not None:
        band = result.band
        notes.append(
            note(
                "curve_band",
                vocabulary.NOTE_TEXTS["curve_band"].format(
                    level=share_text(1.0 - band.alpha),
                    points=count_text(int(band.estimate.size)),
                    critical=f"{band.critical_value:.3f}",
                    coverage=band_coverage(band),
                ),
            )
        )
        if detail == "full":
            names = list(band.grid)
            sections.append(
                SummarySection(
                    "Band over the declared grid",
                    tuple(
                        ", ".join(f"{name}={band.grid[name][i]}" for name in names)
                        + f": {band.estimate[i]:.4g} [{band.lower[i]:.4g}, {band.upper[i]:.4g}]"
                        for i in range(band.estimate.size)
                    ),
                )
            )
    return Summary.build(
        title=vocabulary.EFFECT_CURVE_TITLE,
        header=header,
        tables=[coefficients, quantiles],
        notes=notes,
        sections=sections,
    )


_SIEVE_MODES = {
    "fixed": "fixed size",
    "schedule": "declared schedule",
    "cv": "chosen by cross-validation",
}


def _ep_reason_kind(result: Any) -> str:
    """The kind of an EP curve's gap: ``"theory"`` outside the source's theorems."""
    fit = result.fit
    declared_learner = fit is not None and fit.estimator.final_learner is not None
    if result.sieve.mode == "cv" or declared_learner:
        return "theory"
    return reason_kind(result.status_reason)


def _curve_question(result: Any) -> str:
    """How the effect changes with the modifiers, naming the compared arms when the fit is kept."""
    from ..estimators._point_summary import contrasted_arms

    question = f"how the effect changes with {', '.join(result.modifiers.columns)}"
    fit = result.fit
    nuisance = getattr(fit, "nuisance", None)
    if nuisance is None:
        nuisance = getattr(getattr(fit, "nuisance_fit", None), "nuisance", None)
    data = getattr(fit, "data", None)
    pair = None if nuisance is None or data is None else contrasted_arms(nuisance, data)
    if pair is not None:
        question += f" ({pair[0]} compared with {pair[1]})"
    return question


def _ep_summary(result: Any, *, detail: str) -> Summary:
    """The report of an EP curve: no coefficients with errors, and no interval."""
    sieve = result.sieve
    scale = "difference (CATE)" if result.scale == "difference" else "log ratio (log CRR)"
    header = [
        (vocabulary.QUESTION, _curve_question(result)),
        (vocabulary.MODIFIERS, _modifier_text(result.modifiers)),
        (vocabulary.CURVE_SCALE, scale),
        (vocabulary.METHOD, "EP learner"),
        (
            vocabulary.SIEVE,
            f"size {sieve.chosen} per component, {_SIEVE_MODES[sieve.mode]}",
        ),
        (vocabulary.ROWS, count_text(int(result.in_sample.size))),
        (vocabulary.CURVE_STATUS, result.status),
    ]
    spread = np.quantile(result.in_sample, _QUANTILES)
    places = decimals_for(np.abs(spread))
    tables = [
        SummaryTable(
            ("quantile", "prediction"),
            tuple(
                (Cell(q, f"{q:.2f}"), Cell(float(value), number_text(float(value), places)))
                for q, value in zip(_QUANTILES, spread, strict=True)
            ),
            title="In-sample predictions",
        )
    ]
    if sieve.cv_risks and detail == "full":
        risk_places = decimals_for(np.abs(np.asarray(sieve.cv_risks)))
        tables.append(
            SummaryTable(
                ("size", "cross-validated risk"),
                tuple(
                    (
                        Cell(size, str(size)),
                        Cell(float(risk), number_text(float(risk), risk_places)),
                    )
                    for size, risk in zip(sieve.sizes, sieve.cv_risks, strict=True)
                ),
                title="Sieve sizes (lower risk is better)",
            )
        )
    notes = [
        note("ep_target", vocabulary.NOTE_TEXTS["ep_target"].format(target=result.target_sentence)),
        note("ep_no_interval", vocabulary.NOTE_TEXTS["ep_no_interval"]),
    ]
    if result.status == "experimental":
        notes.append(
            note(
                "ep_experimental",
                vocabulary.NOTE_TEXTS["ep_experimental"].format(
                    reason=vocabulary.EXPERIMENTAL_REASONS[_ep_reason_kind(result)].format(
                        names="the curve"
                    )
                ),
            )
        )
    if result.clipped_share > 0:
        notes.append(
            note(
                "ep_clipped",
                vocabulary.NOTE_TEXTS["ep_clipped"].format(
                    share=share_text(result.clipped_share),
                    width=f"{result.upper_bound - result.lower_bound:g}",
                ),
            )
        )
    if result.outside_share > 0:
        notes.append(
            note(
                "curve_outside_range",
                vocabulary.NOTE_TEXTS["curve_outside_range"].format(
                    share=share_text(result.outside_share),
                    width=f"{result.upper_bound - result.lower_bound:g}",
                ),
            )
        )
    from ..estimators._point_summary import _warning_notes

    notes.extend(_warning_notes(result.fit_warnings))
    return Summary.build(
        title=vocabulary.EFFECT_CURVE_TITLE, header=header, tables=tables, notes=notes
    )


def score_assessment_summary(result: Any, *, detail: str = "short") -> Summary:
    """Build the summary of the check of an external score, or of the comparison of two.

    Parameters
    ----------
    result : ScoreAssessment
        The check.
    detail : {"short", "full"}
        ``"full"`` adds the p-value of each estimate and the fluctuation's span record.

    Returns
    -------
    Summary
        The report.
    """
    detail = check_detail(detail)
    scale = "difference (CATE)" if result.scale == "difference" else "log ratio (log CRR)"
    rows_of = result.rows()
    estimates = [estimate for _, _, estimate in rows_of]
    level = share_text(1.0 - estimates[0].alpha)
    question = f"how well {result.column} predicts the conditional effect"
    if result.compare is not None:
        question += f", compared with {result.compare}"
    header = [
        (vocabulary.QUESTION, question),
        (vocabulary.CURVE_SCALE, scale),
        (vocabulary.METHOD, vocabulary.SCORE_ASSESSMENT_METHOD),
        (vocabulary.CURVE_STATUS, result.status),
    ]
    shown = [e for e in estimates if e.supplies_inference]
    values = [abs(float(e.psi)) for e in estimates] + [
        abs(float(v)) for e in shown for v in (e.std_error, *e.ci)
    ]
    places = decimals_for(np.asarray(values))
    rows = []
    for score, name, estimate in rows_of:
        # The score column names the pair, so the paired row prints its parameter bare.
        parameter = "risk_difference" if name == result.paired_name else name
        cells = [
            Cell(score, score),
            Cell(parameter, parameter),
            Cell(float(estimate.psi), number_text(float(estimate.psi), places)),
        ]
        if estimate.supplies_inference:
            low, high = (float(v) for v in estimate.ci)
            error = float(estimate.std_error)
            cells += [
                Cell(error, number_text(error, places)),
                Cell(low, number_text(low, places)),
                Cell(high, number_text(high, places)),
            ]
        else:
            cells += [Cell(None, vocabulary.NO_INFERENCE_MARK)] * 3
        label = estimate.support.label
        cells.append(Cell(label, label))
        rows.append(tuple(cells))
    columns = f"each of {result.column} and {result.compare}" if result.compare else result.column
    measurements = dict.fromkeys(
        text
        for e in estimates
        for text in (
            *(m.sentence() for m in e.cautions if m.code == "limits_bind"),
            *(n for n in e.assumptions if n.startswith("poor_overlap not checked")),
        )
    )
    notes = [
        note(
            "score_external",
            " ".join(
                [vocabulary.NOTE_TEXTS["score_external"].format(column=columns), *measurements]
            ),
        )
    ]
    if result.compare is not None:
        notes.append(
            note(
                "score_paired",
                vocabulary.NOTE_TEXTS["score_paired"].format(
                    column=result.column, compare=result.compare
                ),
            )
        )
    if not all(e.supplies_inference for e in estimates):
        notes.append(
            note(
                "score_withheld",
                vocabulary.NOTE_TEXTS["score_withheld"].format(mark=vocabulary.NO_INFERENCE_MARK),
            )
        )
    # The two scores share the names of their parameters, so the rows are keyed by score too.
    population = cluster_population_note(
        {name if result.compare is None else f"{score} {name}": e for score, name, e in rows_of}
    )
    if population is not None:
        notes.append(population)
    if result.status == "experimental":
        reason = " ".join(
            part[:1].upper() + part[1:] + "." for part in result.status_reason.split("; ") if part
        )
        notes.append(
            note(
                "score_experimental",
                vocabulary.NOTE_TEXTS["score_experimental"].format(reason=reason),
            )
        )
    sections = []
    if detail == "full":
        sections.append(
            SummarySection(
                "P-values against 0",
                tuple(
                    f"{score}, {'risk_difference' if name == result.paired_name else name}: "
                    + (f"{float(e.pvalue):.3g}" if e.supplies_inference else vocabulary.MISSING)
                    for score, name, e in rows_of
                ),
            )
        )
        span = result.span
        sections.append(
            SummarySection(
                vocabulary.SCORE_ASSESSMENT_SPAN_TITLE,
                (
                    vocabulary.SCORE_ASSESSMENT_SPAN_LINE.format(
                        rank=count_text(int(span["rank"])),
                        columns=count_text(int(span["columns"])),
                        norm=f"{float(span['score_norm']):.2g}",
                    ),
                ),
            )
        )
    return Summary.build(
        title=vocabulary.SCORE_ASSESSMENT_TITLE,
        header=header,
        tables=[
            SummaryTable(
                vocabulary.SCORE_ASSESSMENT_COLUMNS,
                tuple(rows),
                title=f"Estimates with {level} intervals",
            )
        ],
        notes=notes,
        sections=sections,
    )
