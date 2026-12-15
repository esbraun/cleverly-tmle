"""The readable summary of a mediation fit.

``MediationResult.summary()`` builds here, on the shared :mod:`cleverly._summary` layer.  Every
fact is read from the result: the blocks' and effects' estimates, the solved tilts and, on a fit
through :class:`~cleverly.CausalStudy`, the identified question and the study protocol.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._summary import Detail, Summary, SummarySection, count_text, vocabulary
from .._summary._estimates import estimates_table, plain_support_reason
from .._summary._setup import _protocol_section
from ._point_summary import _warning_notes

if TYPE_CHECKING:
    from .mediation import MediationResult


def _header(result: MediationResult) -> tuple[list[tuple[str, str]], int]:
    data = result.data
    folds = result.nuisance.folds.n_folds
    contrast = (
        (
            vocabulary.MEDIATION_INTERVENTIONS,
            ", ".join(item.name for item in result.interventions),
        )
        if result.interventions
        else (
            vocabulary.MEDIATION_CONTRAST,
            vocabulary.MEDIATION_CONTRAST_WORDS.format(
                treated=result.treated, control=result.control
            ),
        )
    )
    left: list[tuple[str, str]] = [
        (vocabulary.QUESTION, vocabulary.MEDIATION_QUESTIONS[result.functional]),
        contrast,
        (vocabulary.MEDIATION_MEDIATORS, ", ".join(data.mediator_columns)),
    ]
    if data.confounder_name is not None:
        left.append((vocabulary.MEDIATION_CONFOUNDER, data.confounder_name))
    right: list[tuple[str, str]] = [
        (vocabulary.ROWS, count_text(data.n)),
        (
            vocabulary.OUT_OF_FOLD,
            vocabulary.MEDIATION_FOLDS_WORD.format(k=folds) if result.cross_fitted else "no",
        ),
    ]
    return [*left, *right], len(left)


def _assumptions(result: MediationResult) -> SummarySection:
    effect = result.identified_effect
    items = (
        tuple(effect.identification.assumptions)
        if effect is not None
        else vocabulary.MEDIATION_ASSUMPTIONS
    )
    lines = [vocabulary.ASSUMPTIONS_LEAD_GENERIC]
    lines.extend(f"- {item}" for item in items)
    return SummarySection(vocabulary.SECTION_ASSUMPTIONS, tuple(lines))


def _settings(result: MediationResult) -> SummarySection:
    tol = max(result.scores.values()) if result.scores else 0.0
    template = (
        vocabulary.MEDIATION_SETTINGS_BOUND_INCREMENTAL
        if result.functional == "incremental"
        else vocabulary.MEDIATION_SETTINGS_BOUND
    )
    lines = [template.format(bound=result.targeting.bound, tol=tol)]
    reasons = dict.fromkeys(
        estimate.support.reason
        for estimate in result.estimates.values()
        if estimate.support.label == vocabulary.EXPERIMENTAL and estimate.support.reason
    )
    for reason in reasons:
        lines.append(
            vocabulary.MEDIATION_SETTINGS_REASON.format(reason=plain_support_reason(reason))
        )
    return SummarySection(vocabulary.SECTION_SETTINGS, tuple(lines))


def mediation_summary(result: MediationResult, detail: Detail) -> Summary:
    """Build the summary of a mediation fit.

    Parameters
    ----------
    result : MediationResult
        The fit.
    detail : {"short", "full"}
        ``"full"`` adds the Assumptions, Settings and Study description sections.

    Returns
    -------
    Summary
        The summary.
    """
    header, split = _header(result)
    table, notes = estimates_table(result.estimates, level=1.0 - result.alpha)
    notes.extend(_warning_notes(result.fit_warnings))
    sections: list[SummarySection] = []
    if detail == "full":
        effect = result.identified_effect
        sections.append(_assumptions(result))
        sections.append(_settings(result))
        sections.append(_protocol_section(None if effect is None else effect.protocol))
    return Summary.build(
        title=vocabulary.MEDIATION_TITLE,
        header=header,
        header_split=split,
        tables=[table],
        notes=notes,
        sections=sections,
    )
