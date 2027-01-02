"""The readable summary of a blip projection fit (X99).

``BlipProjectionResult.summary()`` builds here, on the shared :mod:`cleverly._summary` layer.
Every fact is read from the result: the node layout from its config, the numbers from its
estimates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .._inference_status import (
    DECIDING_ROWS_NOTE,
    NO_REPLICATE_T_BANDS,
    NO_SIMULTANEOUS_BANDS,
    NO_T_REFERENCE_BANDS,
    T_REFERENCE_NOTE,
    supplies_inference,
)
from .._summary import (
    Cell,
    Detail,
    Note,
    Summary,
    SummarySection,
    SummaryTable,
    count_text,
    note,
    vocabulary,
)
from .._summary._estimates import estimates_table, experimental_reason_lines
from .._summary._learners import is_parametric, learner_name
from ..estimators._point_summary import _bands, _decimals_of, _warning_notes
from ..inference.cluster import clusters_text
from ..inference.influence import has_t_reference
from ..inference.replicate import replicate_reference_note
from ._summary import (
    _covariates,
    _time_points,
    estimates_repr,
    in_sample_flexible_note,
    population_facts,
)

if TYPE_CHECKING:
    from .blip import BlipProjectionResult

__all__ = ["blip_meaning", "blip_repr", "blip_summary"]


def _outcome(result: BlipProjectionResult) -> str:
    return str(result.data.outcome_name)


def blip_meaning(result: BlipProjectionResult, name: str) -> str:
    """What one reported coefficient of a blip projection estimates, in plain words.

    Parameters
    ----------
    result : BlipProjectionResult
        The fitted result.
    name : str
        A key of ``result.estimates``.

    Returns
    -------
    str
        The meaning, or the name itself when the summary has no words for it.
    """
    from ._blip_features import _INTERCEPT
    from .blip import blip_name

    for node in result.config.nodes:
        for slot in node.slots:
            for level in node.contrasts:
                for feature in node.features:
                    if blip_name(node, level, feature, slot) != name:
                        continue
                    change = vocabulary.STRUCTURAL_LEVEL.format(
                        A=node.treatment, level=level, ref=node.reference
                    )
                    template = (
                        vocabulary.BLIP_PROJECTION_INTERCEPT
                        if feature == _INTERCEPT
                        else vocabulary.BLIP_PROJECTION_MEANING
                    )
                    return template.format(
                        feature=feature, Y=_slot_outcome(result, slot), change=change, t=node.time
                    )
    return name


def _slot_outcome(result: BlipProjectionResult, slot: tuple[str | None, int | None]) -> str:
    """The outcome a slot's coefficients are about: the outcome, or its risk or mean at a time."""
    cause, horizon = slot
    if horizon is None:
        return _outcome(result)
    if result.data.is_repeated:
        return vocabulary.BLIP_REPEATED_AT.format(Y=_outcome(result), h=horizon)
    return vocabulary.BLIP_RISK_BY.format(
        event=_outcome(result) if cause is None else cause, h=horizon
    )


def _features_table(result: BlipProjectionResult) -> SummaryTable:
    weight = (
        vocabulary.BLIP_WEIGHT_UNIFORM
        if result.config.weights_kind is None
        else vocabulary.BLIP_WEIGHT_KNOWN
    )
    rows = []
    for node in result.config.nodes:
        levels = f"{', '.join(str(level) for level in node.contrasts)} against {node.reference}"
        if node.horizons:
            levels = vocabulary.BLIP_LEVELS_AT.format(
                levels=levels, horizons=", ".join(str(h) for h in node.horizons)
            )
        features = ", ".join(node.features)
        rows.append(
            (
                Cell(node.time, str(node.time)),
                Cell(node.treatment, node.treatment),
                Cell(levels, levels),
                Cell(features, features),
                Cell(weight, weight),
            )
        )
    return SummaryTable(
        (
            vocabulary.TIME,
            vocabulary.BLIP_TREATMENT,
            vocabulary.BLIP_LEVELS,
            vocabulary.BLIP_FEATURES,
            vocabulary.BLIP_WEIGHT,
        ),
        tuple(rows),
        title=vocabulary.BLIP_TITLE,
        kind="other",
    )


def _learners(result: BlipProjectionResult) -> dict[str, Any]:
    estimator = result.estimator
    return {
        "outcome": getattr(estimator, "outcome_learner", None),
        "treatment": getattr(estimator, "treatment_learner", None),
    }


def _header(result: BlipProjectionResult) -> tuple[list[tuple[str, str]], int]:
    from ._summary import _outcome_fact

    data = result.data
    left: list[tuple[str, str]] = [
        (vocabulary.QUESTION, vocabulary.BLIP_PROJECTION_QUESTION.format(Y=_outcome(result))),
        (vocabulary.OUTCOME, _outcome_fact(result._node_fits[0])),
        (vocabulary.TREATMENT, ", ".join(data.treatment_names)),
    ]
    covariates = _covariates(result)  # type: ignore[arg-type]
    if covariates is not None:
        left.append((vocabulary.ADJUSTED_FOR, covariates))
    if data.censoring_names:
        left.append(
            (
                vocabulary.CENSORING,
                vocabulary.CENSORING_FACT.format(names=", ".join(data.censoring_names)),
            )
        )
    left.append((vocabulary.METHOD, vocabulary.BLIP_PROJECTION_METHOD))
    left.extend(population_facts(data))
    learners = _learners(result)
    right: list[tuple[str, str]] = [
        (vocabulary.UNITS if data.panel is not None else vocabulary.ROWS, count_text(result.n)),
        (vocabulary.TIME_POINTS, _time_points(result)),  # type: ignore[arg-type]
        (
            vocabulary.OUT_OF_FOLD,
            "no" if result.config.n_folds <= 1 else f"{result.config.n_folds} folds",
        ),
        (vocabulary.OUTCOME_MODEL, learner_name(learners["outcome"])),
        (vocabulary.TREATMENT_MODEL, learner_name(learners["treatment"])),
    ]
    return [*left, *right], len(left)


def _notes(result: BlipProjectionResult) -> list[Note]:
    notes = [
        note(
            "blip_projection",
            f"{vocabulary.NOTE_TEXTS['blip_projection']} {vocabulary.BLIP_NODE_FITS}",
        )
    ]
    inferential = any(estimate.supplies_inference for estimate in result.estimates.values())
    if result.config.n_folds <= 1 and inferential:
        flexible = any(
            learner is not None and not is_parametric(learner)
            for learner in _learners(result).values()
        )
        if flexible:
            notes.append(in_sample_flexible_note(result.estimator, result.data))
    if result.data.is_survival or result.data.is_competing:
        notes.append(note("blip_at_risk", vocabulary.NOTE_TEXTS["blip_at_risk"]))
    if result.data.is_weighted:
        notes.append(note("weighted_population", vocabulary.NOTE_TEXTS["weighted_population"]))
    notes.extend(_warning_notes(result.fit_warnings))
    return notes


def _settings(result: BlipProjectionResult) -> SummarySection:
    config = result.config
    data = result.data
    lines: list[str] = []
    if config.n_folds > 1:
        lines.append(f"Folds: {config.n_folds}.")
    lines.append(
        vocabulary.STRUCTURAL_FAMILY.format(
            family=vocabulary.FAMILY_WORDS.get(config.family, config.family)
        )
    )
    estimates = result.estimates
    t_reference = has_t_reference(estimates)
    if (
        result.simultaneous is None
        and len(estimates) > 1
        and not supplies_inference(result.inference_status)
    ):
        lines.append(NO_SIMULTANEOUS_BANDS)
    elif result.simultaneous is None and len(estimates) > 1 and t_reference:
        replicated = any(value.replicate is not None for value in estimates.values())
        lines.append(NO_REPLICATE_T_BANDS if replicated else NO_T_REFERENCE_BANDS)
    replicate_note = replicate_reference_note(dict(estimates)) if t_reference else None
    if replicate_note is not None:
        # A replicate fit's reference is its design df, which no cluster count sets (X2).
        lines.append(replicate_note)
    elif t_reference and data.cluster is not None:
        lines.append(
            T_REFERENCE_NOTE.format(
                clusters=clusters_text(
                    data.cluster, weights=data.weights if data.is_weighted else None
                ),
                stratum="",
            )
        )
    elif t_reference:
        lines.append(DECIDING_ROWS_NOTE)
    lines.extend(experimental_reason_lines(estimates))
    return SummarySection(vocabulary.SECTION_SETTINGS, tuple(lines))


def _assumptions() -> SummarySection:
    lines = [vocabulary.ASSUMPTIONS_LEAD_GENERIC]
    lines.extend(f"- {item}" for item in vocabulary.LONGITUDINAL_ASSUMPTIONS)
    lines.append(f"- model restriction: {vocabulary.BLIP_PROJECTION_RESTRICTION}")
    return SummarySection(vocabulary.SECTION_ASSUMPTIONS, tuple(lines))


def blip_summary(result: BlipProjectionResult, detail: Detail) -> Summary:
    """Build the summary of a blip projection fit.

    Parameters
    ----------
    result : BlipProjectionResult
        The fitted result.
    detail : {"short", "full"}
        ``"full"`` adds the Assumptions, Settings, Method details and Study description
        sections.

    Returns
    -------
    Summary
        The summary.
    """
    level_value = 1.0 - result.config.alpha_sig
    level = f"{level_value * 100:g}%"
    header, split = _header(result)
    table, notes = estimates_table(result.estimates, level=level_value)
    tables = [
        table,
        SummaryTable(
            ("", vocabulary.MEANING),
            tuple(
                (Cell(name, name), Cell.of(blip_meaning(result, name))) for name in result.estimates
            ),
            title=vocabulary.KEY_TITLE,
        ),
        _features_table(result),
    ]
    bands = _bands(result, _decimals_of(table), level)  # type: ignore[arg-type]
    if bands is not None:
        tables.append(bands[0])
        notes.append(bands[1])
    notes.extend(_notes(result))
    sections: list[SummarySection] = []
    if detail == "full":
        sections.append(_assumptions())
        sections.append(_settings(result))
        sections.append(
            SummarySection(vocabulary.SECTION_METHOD, (vocabulary.BLIP_PROJECTION_CONSTRUCTION,))
        )
        sections.append(SummarySection(vocabulary.SECTION_STUDY, (vocabulary.NO_PROTOCOL,)))
    return Summary.build(
        title=vocabulary.BLIP_PROJECTION_TITLE,
        header=header,
        header_split=split,
        tables=tables,
        notes=notes,
        sections=sections,
    )


def blip_repr(result: BlipProjectionResult) -> str:
    """The one-line repr of a blip projection fit.

    Parameters
    ----------
    result : BlipProjectionResult
        The fitted result.

    Returns
    -------
    str
        The repr.
    """
    return estimates_repr(
        type(result).__name__,
        result.estimates,
        n=result.n,
        method="TMLE",
        alpha=result.config.alpha_sig,
    )
