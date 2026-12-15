"""The printed summary of a :class:`~cleverly.sensitivity.CovariateBalance` (X92 V11).

The sentences that say what a difference divides by, how a unit counts after weighting and
where the probabilities come from are built here once; the love plot prints the same ones.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from . import Cell, Summary, SummarySection, SummaryTable, note, vocabulary
from ._estimates import without_roadmap
from ._render import count_text, number_text, pvalue_text

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Mapping

    from ..sensitivity.balance import BalanceRow, CovariateBalance

__all__ = [
    "balance_summary",
    "cannot_show_text",
    "descriptive_bands",
    "descriptive_text",
    "family_text",
    "finding_texts",
    "probability_words",
    "reference_text",
    "rest_text",
    "source_text",
    "weights_text",
]

#: Decimals of a difference.
_DECIMALS = 3


def _size(value: float) -> bool:
    return math.isfinite(value)


def probability_words(balance: CovariateBalance) -> Mapping[str, str]:
    """The words for where the balance's probabilities come from.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.

    Returns
    -------
    Mapping of str to str
        The phrases a balance text fills in: ``own``, ``prob``, ``weights`` and ``cause``.
    """
    if balance.representer:
        return vocabulary.BALANCE_PROBABILITY_WORDS["representer"]
    return vocabulary.BALANCE_PROBABILITY_WORDS["declared" if balance.declared else "fitted"]


def descriptive_text(balance: CovariateBalance) -> str:
    """That the differences are descriptive, and what each one is divided by.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.

    Returns
    -------
    str
        The sentence.
    """
    spreads = vocabulary.BALANCE_SPREAD_TEXTS
    if balance.estimand in ("att", "atc"):
        spread = spreads[balance.estimand]
    elif balance.n_arms > 2:
        spread = spreads["pooled_arms"].format(arms=balance.n_arms)
    else:
        spread = spreads["pooled_two"]
    words = probability_words(balance)
    if balance.reference is not None:
        return vocabulary.NOTE_TEXTS["balance_tested"].format(
            spread=spread, weights=words["weights"], score=words["score"]
        )
    return vocabulary.NOTE_TEXTS["balance_descriptive"].format(
        spread=spread, weights=words["weights"]
    )


def descriptive_bands(balance: CovariateBalance) -> bool:
    """Whether a table's bands are a survey design's descriptive ones.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.

    Returns
    -------
    bool
        ``True`` when no row of the table can be a finding.
    """
    from ..sensitivity._balance_bands import DESIGN_BAND_FORMS

    return DESIGN_BAND_FORMS.get(str(balance.reference)) == "descriptive"


def family_text(balance: CovariateBalance) -> str | None:
    """The family rule of a table with bands, or ``None`` without bands.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.

    Returns
    -------
    str or None
        The sentence.
    """
    if balance.reference is None or not balance.family_size:
        return None
    alpha = 0.05 / balance.family_size
    template = (
        vocabulary.BALANCE_FAMILY_DESCRIPTIVE
        if descriptive_bands(balance)
        else vocabulary.NOTE_TEXTS["balance_family"]
    )
    return template.format(
        alpha=f"{alpha:.2g}", family=balance.family_size, level=balance.band_level
    )


def reference_text(balance: CovariateBalance) -> str | None:
    """The reference line: the draws, the resolution and the seed, or the normal reference.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.

    Returns
    -------
    str or None
        The sentences, or ``None`` without bands.
    """
    if balance.reference is None:
        return None
    texts = vocabulary.BALANCE_REFERENCE_TEXTS
    if balance.reference == "replicate_t":
        return texts["replicate_t"].format(df=balance.df)
    if balance.reference != "randomization":
        return texts[balance.reference]
    text = texts["randomization"].format(
        draws=count_text(balance.draws), resolution=f"{balance.resolution:.2g}", seed=balance.seed
    )
    if balance.declared:
        text = f"{text} {texts['declared']}"
    return text


def finding_texts(balance: CovariateBalance) -> tuple[str, ...]:
    """One sentence per row outside its null band.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.

    Returns
    -------
    tuple of str
        The sentences.
    """
    several = len(balance.contrasts) > 1
    cause = probability_words(balance)["cause"]
    return tuple(
        vocabulary.BALANCE_FINDING_LINE.format(
            row=f"{row.covariate} ({row.contrast})" if several else row.covariate,
            value=number_text(row.smd_weighted, _DECIMALS),
            low=number_text(row.smd_null_low, _DECIMALS),
            high=number_text(row.smd_null_high, _DECIMALS),
            p=pvalue_text(row.smd_weighted_p),
            cause=cause,
        )
        for row in balance.findings
    )


def cannot_show_text(balance: CovariateBalance) -> str:
    """What a table with bands cannot show (the shared sentences of ``iw_cannot_show``).

    A table prints its own reference sentence and none of the inverse-weight ones, and leaves
    out the sentence on the calibration test's groups of the score, which it does not run. On
    declared probabilities only the first sentence applies: the others describe a learned
    score's out-of-fold predictions, and no model was fitted.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.

    Returns
    -------
    str
        The sentences.
    """
    from ..validation._weight_calibration import iw_cannot_show

    shared = iw_cannot_show(groups=False)
    return shared[0] if balance.declared else " ".join(shared)


def band_text(low: float, high: float) -> str:
    """A null band as ``[low, high]``, ``-`` when it is missing.

    Parameters
    ----------
    low : float
        The lower end.
    high : float
        The upper end.

    Returns
    -------
    str
        The text.
    """
    if math.isnan(low) or math.isnan(high):
        return vocabulary.MISSING
    return f"[{number_text(low, _DECIMALS)}, {number_text(high, _DECIMALS)}]"


def source_text(balance: CovariateBalance) -> str:
    """Where the propensities come from: in-sample, out-of-fold, or the first repeat.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.

    Returns
    -------
    str
        The sentence.
    """
    sources = vocabulary.BALANCE_SOURCE_TEXTS
    if balance.representer:
        return sources["representer"]
    if balance.declared:
        return sources["declared"]
    if not balance.cross_fitted:
        return sources["in_sample"]
    if balance.n_repeats > 1:
        return sources["repeats"].format(repeats=balance.n_repeats)
    return sources["out_of_fold"]


def weights_text(balance: CovariateBalance) -> str:
    """How a unit counts after weighting, within which limits, and before weighting.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.

    Returns
    -------
    str
        The sentences.
    """
    # A declared probability is never moved: the fit refuses limits that would move one.
    limits = (
        ""
        if balance.limits is None or balance.declared
        else f", kept within [{balance.limits[0]:.3g}, {balance.limits[1]:.3g}]"
    )
    key = "representer" if balance.representer else balance.estimand
    text = vocabulary.BALANCE_WEIGHT_TEXTS[(key, balance.weighted_data)]
    words = probability_words(balance)
    return text.format(limits=limits, own=words["own"], prob=words["prob"])


def rest_text(balance: CovariateBalance, part: str) -> str | None:
    """That each comparison is one arm against the rest, or ``None`` when none is.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.
    part : {"table", "panel"}
        What holds one comparison.

    Returns
    -------
    str or None
        The sentence.
    """
    if balance.estimand != "ate" or balance.n_arms <= 2:
        return None
    return vocabulary.NOTE_TEXTS["balance_rest"].format(part=part)


def balance_summary(balance: CovariateBalance, detail: str) -> Summary:
    """Build the summary of a covariate balance.

    Parameters
    ----------
    balance : CovariateBalance
        The balance.
    detail : {"short", "full"}
        ``"full"`` adds the group means and the spread each difference divides by.

    Returns
    -------
    Summary
        The report.
    """
    threshold = balance.threshold
    covariates = list(dict.fromkeys(row.covariate for row in balance.rows))
    before = sum(
        1
        for row in balance.rows
        if _size(row.smd_unweighted) and abs(row.smd_unweighted) > threshold
    )
    after = sum(
        1 for row in balance.rows if _size(row.smd_weighted) and abs(row.smd_weighted) > threshold
    )
    finite = [row for row in balance.rows if _size(row.smd_weighted)]
    worst = max(finite, key=lambda row: abs(row.smd_weighted)) if finite else None
    header = [
        (vocabulary.BALANCE_TREATMENT, balance.treatment),
        (vocabulary.BALANCE_WEIGHTS_FOR, vocabulary.BALANCE_ESTIMAND_WORDS[balance.estimand]),
        (vocabulary.BALANCE_COVARIATES, count_text(len(covariates))),
        (vocabulary.BALANCE_HELD_AGAINST, f"{threshold:g}"),
        (vocabulary.ROWS, count_text(balance.n)),
    ]
    if worst is not None:
        header.append(
            (
                vocabulary.BALANCE_LARGEST,
                f"{worst.covariate} ({number_text(abs(worst.smd_weighted), _DECIMALS)})",
            )
        )
    tested = balance.reference is not None
    if tested:
        header.append((vocabulary.FAMILY_LEVEL, str(balance.band_level)))
        header.append(
            (
                vocabulary.BALANCE_FINDINGS,
                vocabulary.BALANCE_FINDINGS_DESCRIPTIVE
                if descriptive_bands(balance)
                else f"{len(balance.findings)} of {count_text(balance.family_size)}",
            )
        )
    columns = vocabulary.BALANCE_BAND_COLUMNS if tested else vocabulary.BALANCE_COLUMNS
    tables = []
    for contrast in balance.contrasts:
        rows = sorted(
            balance.rows_of(contrast),
            key=lambda row: -abs(row.smd_unweighted) if _size(row.smd_unweighted) else 0.0,
        )
        cells = [
            (
                Cell(row.covariate, row.covariate),
                Cell(row.smd_unweighted, number_text(row.smd_unweighted, _DECIMALS)),
                Cell(row.smd_weighted, number_text(row.smd_weighted, _DECIMALS)),
            )
            + (
                (
                    Cell(
                        (row.smd_null_low, row.smd_null_high),
                        band_text(row.smd_null_low, row.smd_null_high),
                    ),
                    Cell(row.smd_weighted_p, pvalue_text(row.smd_weighted_p)),
                )
                if tested
                else ()
            )
            for row in rows
        ]
        tables.append(
            SummaryTable(
                columns, tuple(cells), title=contrast if len(balance.contrasts) > 1 else None
            )
        )
    readings = vocabulary.BALANCE_READINGS
    if worst is not None and abs(worst.smd_weighted) > threshold:
        reading = readings["residual"].format(
            before=before,
            after=after,
            total=len(balance.rows),
            threshold=f"{threshold:g}",
            worst=worst.covariate,
            size=number_text(abs(worst.smd_weighted), _DECIMALS),
            cause=probability_words(balance)["cause"],
        )
    else:
        reading = readings["balanced"].format(
            before=before, after=after, total=len(balance.rows), threshold=f"{threshold:g}"
        )
    if tested and descriptive_bands(balance):
        reading += vocabulary.BALANCE_DESCRIPTIVE_READING.format(
            outside=sum(_outside(row) for row in balance.rows), family=balance.family_size
        )
    elif tested:
        reading += vocabulary.BALANCE_TESTED_READING.format(
            findings=len(balance.findings), family=balance.family_size
        )
    notes = []
    findings = finding_texts(balance)
    if findings:
        notes.append(note("balance_finding", " ".join(findings)))
    notes.append(
        note("balance_tested" if tested else "balance_descriptive", descriptive_text(balance))
    )
    notes.append(
        note(
            "balance_weights",
            vocabulary.NOTE_TEXTS["balance_weights"].format(
                weights=weights_text(balance), source=source_text(balance)
            ),
        )
    )
    family = family_text(balance)
    if family is not None:
        notes.append(note("balance_family", family))
    reference = reference_text(balance)
    if reference is not None:
        notes.append(note("balance_reference", reference))
    if balance.band_note:
        notes.append(note("balance_band", without_roadmap(balance.band_note).strip()))
    rest = rest_text(balance, "table")
    if rest is not None:
        notes.append(note("balance_rest", rest))
    notes.append(note("balance_unlisted", vocabulary.NOTE_TEXTS["balance_unlisted"]))
    if tested:
        notes.append(note("balance_cannot_show", cannot_show_text(balance)))
    sections: tuple[SummarySection, ...] = ()
    if detail == "full":
        sections = tuple(
            SummarySection(
                contrast if len(balance.contrasts) > 1 else vocabulary.BALANCE_MEANS_TITLE,
                tuple(
                    vocabulary.BALANCE_MEANS_LINE.format(
                        covariate=row.covariate,
                        group=number_text(row.mean_group, 4),
                        rest=number_text(row.mean_rest, 4),
                        group_weighted=number_text(row.mean_group_weighted, 4),
                        rest_weighted=number_text(row.mean_rest_weighted, 4),
                        spread=number_text(row.spread, 4),
                    )
                    + (
                        vocabulary.BALANCE_SE_PART.format(se=number_text(row.smd_weighted_se, 4))
                        if math.isfinite(row.smd_weighted_se)
                        else ""
                    )
                    for row in balance.rows_of(contrast)
                ),
            )
            for contrast in balance.contrasts
        )
    return Summary.build(
        title=vocabulary.BALANCE_TITLE,
        header=header,
        tables=tables,
        notes=notes,
        reading=reading,
        sections=sections,
    )


def _outside(row: BalanceRow) -> bool:
    """Whether a row's finite difference lies strictly outside its finite band."""
    low, high, value = row.smd_null_low, row.smd_null_high, row.smd_weighted
    if not (math.isfinite(value) and math.isfinite(low) and math.isfinite(high)):
        return False
    return bool(value < low or value > high)
