"""Small summaries of two records a longitudinal fit keeps (X89 T2).

``result.msm_fits`` holds the working-model coefficients of an MSM fit, and an SNMM result's
``structural_diagnostics`` holds what the fit measured about positivity. Each prints one table,
and the result's own summary is where their estimates are read with intervals.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._summary import (
    Cell,
    Detail,
    Summary,
    SummarySection,
    SummaryTable,
    count_text,
    short_repr,
    vocabulary,
)

if TYPE_CHECKING:
    from .msm import MSMRegimenFit
    from .structural import StructuralDiagnostics


def _number(value: float) -> str:
    return vocabulary.MISSING if not np.isfinite(value) else f"{value:.4g}"


def msm_fit_summary(fit: MSMRegimenFit, detail: Detail) -> Summary:
    """Build the summary of one cause's working-model coefficients.

    Parameters
    ----------
    fit : MSMRegimenFit
        The fit.
    detail : {"short", "full"}
        ``"full"`` adds what the coefficients summarize.

    Returns
    -------
    Summary
        The summary.
    """
    model = fit.model
    header = [
        (vocabulary.MSM_LINK, model.link),
        (vocabulary.MSM_CELLS, count_text(len(model.cells))),
        (vocabulary.MSM_CONVERGED, vocabulary.YES if fit.converged else vocabulary.NO),
    ]
    if fit.cause is not None:
        header.insert(0, (vocabulary.MSM_CAUSE_LABEL, str(fit.cause)))
    beta = np.asarray(fit.beta, dtype=float)
    table = SummaryTable(
        (vocabulary.MSM_TERM, vocabulary.MSM_COEFFICIENT),
        tuple(
            (Cell(term, term), Cell(float(value), _number(float(value))))
            for term, value in zip(model.terms, beta, strict=True)
        ),
        title=vocabulary.MSM_TABLE,
        kind="other",
    )
    scale = vocabulary.MSM_LINK_WORDS.get(model.link, f"the {model.link} link")
    sections = (
        [
            SummarySection(
                vocabulary.SECTION_HOW_TO_READ, (vocabulary.MSM_HOW_TO_READ.format(scale=scale),)
            )
        ]
        if detail == "full"
        else []
    )
    return Summary.build(
        title=vocabulary.MSM_FIT_TITLE,
        header=header,
        header_split=len(header),
        tables=[table],
        reading=vocabulary.MSM_FIT_READING,
        sections=sections,
    )


def msm_fit_repr(fit: MSMRegimenFit) -> str:
    """The one-line repr of one cause's working-model coefficients.

    Parameters
    ----------
    fit : MSMRegimenFit
        The fit.

    Returns
    -------
    str
        For example ``MSMRegimenFit(terms=2, link=identity, converged=yes)``.
    """
    facts: list[tuple[str, object]] = []
    if fit.cause is not None:
        facts.append(("cause", fit.cause))
    facts += [
        ("terms", len(fit.model.terms)),
        ("link", fit.model.link),
        ("converged", vocabulary.YES if fit.converged else vocabulary.NO),
    ]
    return short_repr(type(fit).__name__, facts)


def _rows_text(information: float) -> str:
    """Rows' worth of information, to one decimal below 100."""
    if np.isnan(information):
        return vocabulary.MISSING
    return f"{information:,.1f}" if information < 100 else f"{information:,.0f}"


def _few_rows_table(diagnostics: StructuralDiagnostics) -> SummaryTable:
    """The least-informed cell and the largest share of one row or cluster at each time."""
    rows = []
    for index, unit in enumerate(diagnostics.largest_share):
        cell = diagnostics.limiting_cell[index] if diagnostics.limiting_cell else None
        if cell is None:
            shown = [Cell(None, vocabulary.MISSING)] * 3
        else:
            level = vocabulary.DIAGNOSTICS_LEVEL.format(level=cell.level, reference=cell.reference)
            shown = [
                Cell(cell.cell, f"{cell.cell}, {level}" if cell.cell else level),
                Cell(cell.rows, count_text(cell.rows)),
                Cell(cell.information, _rows_text(cell.information)),
            ]
        rows.append(
            (
                Cell(index + 1, vocabulary.DIAGNOSTICS_TIME.format(time=index + 1)),
                *shown,
                Cell(unit, f"{unit:.1%}"),
            )
        )
    return SummaryTable(
        (
            vocabulary.DIAGNOSTICS_NODE,
            vocabulary.DIAGNOSTICS_CELL,
            vocabulary.DIAGNOSTICS_CELL_ROWS,
            vocabulary.DIAGNOSTICS_CELL_WORTH,
            vocabulary.DIAGNOSTICS_UNIT,
        ),
        tuple(rows),
        title=vocabulary.DIAGNOSTICS_CELL_TABLE,
        kind="other",
    )


def structural_diagnostics_summary(diagnostics: StructuralDiagnostics, detail: Detail) -> Summary:
    """Build the summary of what an SNMM fit measured about positivity.

    Parameters
    ----------
    diagnostics : StructuralDiagnostics
        The record.
    detail : {"short", "full"}
        ``"full"`` adds what each column measures.

    Returns
    -------
    Summary
        The summary.
    """
    eigenvalues = diagnostics.smallest_eigenvalue
    shares = diagnostics.extreme_share
    ratios = tuple(
        float(np.nanmin(ratio)) if np.isfinite(ratio).any() else float("nan")
        for ratio in diagnostics.identification_ratio
    )
    count = max(len(eigenvalues), len(shares), len(ratios))

    def at(values: tuple[float, ...], index: int) -> float:
        return values[index] if index < len(values) else float("nan")

    rows = []
    for index in range(count):
        eigenvalue, share = at(eigenvalues, index), at(shares, index)
        ratio = at(ratios, index)
        rows.append(
            (
                Cell(index + 1, vocabulary.DIAGNOSTICS_TIME.format(time=index + 1)),
                Cell(eigenvalue, _number(eigenvalue)),
                Cell(share, vocabulary.MISSING if np.isnan(share) else f"{share:.1%}"),
                Cell(ratio, _number(ratio)),
            )
        )
    table = SummaryTable(
        (
            vocabulary.DIAGNOSTICS_NODE,
            vocabulary.DIAGNOSTICS_EIGENVALUE,
            vocabulary.DIAGNOSTICS_EXTREME,
            vocabulary.DIAGNOSTICS_RATIO,
        ),
        tuple(rows),
        title=vocabulary.DIAGNOSTICS_TABLE,
        kind="other",
    )
    header = [
        (vocabulary.DIAGNOSTICS_CONSTANT, count_text(diagnostics.n_constant_fits)),
    ]
    tables = [table]
    if diagnostics.largest_share:
        tables.append(_few_rows_table(diagnostics))
    return Summary.build(
        title=vocabulary.DIAGNOSTICS_TITLE,
        header=header,
        header_split=len(header),
        tables=tables,
        sections=(
            [SummarySection(vocabulary.SECTION_HOW_TO_READ, (vocabulary.DIAGNOSTICS_READING,))]
            if detail == "full"
            else []
        ),
    )


def structural_diagnostics_repr(diagnostics: StructuralDiagnostics) -> str:
    """The one-line repr of what an SNMM fit measured about positivity.

    Parameters
    ----------
    diagnostics : StructuralDiagnostics
        The record.

    Returns
    -------
    str
        For example ``StructuralDiagnostics(smallest eigenvalue=0.21, constant fits=0)``.
    """
    eigenvalues = diagnostics.smallest_eigenvalue
    smallest = _number(min(eigenvalues)) if eigenvalues else vocabulary.MISSING
    return short_repr(
        type(diagnostics).__name__,
        [("smallest eigenvalue", smallest), ("constant fits", diagnostics.n_constant_fits)],
    )
