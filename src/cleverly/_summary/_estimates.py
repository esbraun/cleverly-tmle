"""The estimates table, the one place a summary applies the inference-status rule.

``docs/architecture-invariants.md`` (inference status) requires that a reader of a spread
branch on each estimate's ``supplies_inference``. This builder does that for every
summary: a fit whose estimates supply no inference prints the estimate and the diagnostic
spread under its diagnostic label, a row that supplies none in an otherwise inferential
table is starred with its inference cells empty, and the ``no_inference`` note gives the
status's plain reason from ``STATUS_RECORDS``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from .._inference_status import display_status

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._inference_status import InferenceStatus

from .._inference_status import (
    ARM_COUNT_UNAVAILABLE_REASON,
    CONSTANT_OUTCOME_REASON,
    COUNTED_RULE_ROWS,
    DECIDING_ROWS_NOTE,
    ESTIMAND_FLOOR_STATUSES,
    FEW_CLUSTER_THRESHOLD,
    SPARSE_ARM_STATUS,
    SPARSE_ROWS_REASON,
    is_labelled,
    status_record,
)
from .._support import (
    CLUSTER_POPULATION,
    POLICY_TIE,
    RULE_CONDITIONS,
    UNCLASSIFIED,
    UNDECLARED_BOUNDS,
    Support,
    outcome_conditions,
    support_conditions,
)
from ..inference.cluster import SampledClusters, absent_cluster_share
from ..inference.influence import ParameterEstimate, spread_name
from ..inference.replicate import replicate_reference_note
from . import Cell, Note, SummaryTable, note, vocabulary
from ._render import decimals_for, number_text, pvalue_text


def _names(names: list[str]) -> str:
    return ", ".join(names)


#: The statuses a summary follows with each estimate's own effective cluster count, the number
#: the status read (X151-F1).
_CLUSTER_COUNT_STATUSES = frozenset({"no_cluster_variance_plugin", "few_cluster_plugin"})


def _cluster_counts(names: list[str], estimates: Mapping[str, Any]) -> str:
    """The effective cluster count each named estimate's status read, one sentence per count.

    Empty when no named estimate records a count (an unclustered or replicate fit).
    """
    groups: dict[tuple[float, int], list[str]] = {}
    for name in names:
        effective = getattr(estimates[name], "effective_clusters", None)
        if effective is not None:
            key = (round(float(effective), 2), int(estimates[name].n_clusters))
            groups.setdefault(key, []).append(name)
    sentences = []
    for (effective, count), group in groups.items():
        verb = "reads" if len(group) == 1 else "read"
        template = (
            vocabulary.CLUSTERS_CONCENTRATED if effective < count else vocabulary.CLUSTERS_EFFECTIVE
        )
        sentences.append(
            template.format(names=_names(group), verb=verb, count=count, effective=effective)
        )
    return "".join(f" {sentence}" for sentence in sentences)


def _spread_label(status: str) -> str:
    """The label of the diagnostic spread an estimate with this status prints."""
    return vocabulary.SPREAD_LABELS[spread_name("std_err", cast("InferenceStatus", status))]


#: The first sentence of a record whose row measured other targets
#: (:func:`~cleverly._support.qualify_target`), or had no calibration for a restricted mean.
_UNMEASURED_TARGET = re.compile(
    r"^Row \S+ (?:measured .*?, not this estimate\.|did not measure |has no calibration for this )"
)


def reason_kind(reason: str) -> str:
    """Which kind of gap a support reason names: a key of ``EXPERIMENTAL_REASONS``.

    Parameters
    ----------
    reason : str
        An estimate's ``support.reason``.

    Returns
    -------
    str
        ``"no_row"`` when no validation study covers the configuration, ``"family"`` when
        the study covers other outcome types or interval kinds, ``"target"`` when it covers
        the configuration but did not measure this estimate, ``"learned_rule"`` for a fit of the
        value of a rule it learned, ``"optimal_rule"`` for the value of the optimal rule,
        ``"beside_learned_rule"`` for a fixed rule or the natural
        course in such a fit, ``"condition"`` otherwise.
    """
    if reason.startswith("No registered study"):
        return "no_row"
    if reason.startswith("This fit targets the value of a rule that it learned"):
        return "learned_rule"
    if reason.startswith("This fit targets the value of the optimal rule."):
        return "optimal_rule"
    if reason.startswith("This fit also learns a treatment rule"):
        return "beside_learned_rule"
    if " licenses the " in reason or " licenses no " in reason:
        return "family"
    if _UNMEASURED_TARGET.search(reason):
        return "target"
    return "condition"


#: A validation-row id (``T01.continuous``), a roadmap id (``F18``, ``RM42b``) or a support
#: id (``G12``): library bookkeeping a reader of the analysis has no use for.
_ID = re.compile(r"\b(?:[A-Z]{1,2}\d+[a-z]?(?:\.[A-Za-z_]+)*)\b")


#: A quoted label, with a quote inside it escaped.
_QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"')


#: A sentence that points at a roadmap item, and a roadmap id in parentheses.
_ROADMAP_SENTENCE = re.compile(r"\s*\b[A-Z]{1,2}\d+[a-z]? in docs/roadmap\.md\b[^.]*\.")
_ROADMAP_PAREN = re.compile(r"\s*\(\s*(?:roadmap\s+)?[A-Z]{1,2}\d+[a-z]?(?:\s+part\s+[a-z])?\s*\)")


#: A part of a roadmap item named in a refusal, such as ``"Part C of X132"``.
_ROADMAP_PART = re.compile(r"\bPart [A-Z] of [A-Z]{1,2}\d+[a-z]?\b")


def _later_work(match: re.Match[str]) -> str:
    before = match.string[: match.start()].rstrip()
    return "Later work" if not before or before.endswith((".", ":")) else "later work"


def without_roadmap(text: str) -> str:
    """Library prose with its roadmap pointers taken out.

    Only a sentence of the form ``"X58 in docs/roadmap.md ..."``, an id in parentheses and
    a named part of an item (``"Part C of X132"``, which reads ``"later work"``) go; a bare
    name such as a column called ``X1`` stays as written.

    Parameters
    ----------
    text : str
        A warning message or a method's description.

    Returns
    -------
    str
        The text without the pointers.
    """
    text = _ROADMAP_PAREN.sub("", _ROADMAP_SENTENCE.sub("", text))
    return _ROADMAP_PART.sub(_later_work, text).strip()


def additional_support_reason(reason: str, noted: str | None = None) -> str:
    """The detailed reason beyond the standing conditions the notes already print.

    Parameters
    ----------
    reason : str
        A ``support.reason``.
    noted : str or None, default=None
        The reason whose conditions the notes print, when it is another record's: an estimate's
        for its bootstrap interval. ``None`` when the notes print every condition of ``reason``.

    Returns
    -------
    str
        The reason in plain words, without the conditions already printed.
    """
    for text in support_conditions(reason if noted is None else noted):
        reason = reason.replace(f"{text} ", "").replace(text, "")
    return plain_support_reason(reason.strip())


def plain_status_reason(estimate: ParameterEstimate) -> str:
    """The plain sentences of an estimate's inference status.

    They are the ``plain_reason`` of the status's record, except that a ``sparse_arm_plugin``
    estimate says which case it is: its variance carries the leverage correction, it keeps a
    jackknife or replicate-weight variance, few rows decide the coefficient, a
    part of its variance comes from cells whose outcome never varies, its estimand has no derived
    correction, or its fit has no count of the arm's rows. A contrast of a trial with external
    data names the function its interval targets. A projection or working-model
    coefficient below its cluster floor takes the floor's status, which outranks that one, so its
    sentences name the few rows or the sparse arm first.

    Parameters
    ----------
    estimate : ParameterEstimate
        An estimate whose status is labelled.

    Returns
    -------
    str
        The sentences.
    """
    if estimate.inference == SPARSE_ARM_STATUS:
        if ARM_COUNT_UNAVAILABLE_REASON in estimate.support.reason:
            return vocabulary.SPARSE_ARM_UNCOUNTED
        if CONSTANT_OUTCOME_REASON in estimate.support.reason:
            few = SPARSE_ROWS_REASON in estimate.support.reason
            return " ".join([vocabulary.SPARSE_ROWS] * few + [vocabulary.CONSTANT_OUTCOME])
        if estimate.deciding:
            words = [vocabulary.SPARSE_ROWS] * any(part.sparse for part in estimate.deciding)
            words += [vocabulary.CONSTANT_OUTCOME] * any(
                part.silent_label for part in estimate.deciding
            )
            return " ".join(words) or vocabulary.SPARSE_ARM_PROJECTION
        if SPARSE_ROWS_REASON in estimate.support.reason:
            return vocabulary.SPARSE_ROWS
        if estimate.jackknife is not None or estimate.replicate is not None:
            return vocabulary.SPARSE_ARM_OWN_VARIANCE
        if estimate.leverage is not None:
            if estimate.leverage.scales_variance:
                return vocabulary.SPARSE_ARM_WIDENED
            return vocabulary.SPARSE_ARM_OWN_VARIANCE
        if COUNTED_RULE_ROWS in estimate.support.reason:
            return vocabulary.SPARSE_RULE_UNCORRECTED
        if estimate.support != UNCLASSIFIED:
            return vocabulary.SPARSE_ARM_UNCORRECTED
    if vocabulary.WORKING_MODEL_CONTRAST_REASON in estimate.support.reason:
        return vocabulary.WORKING_MODEL_CONTRAST
    plain = status_record(estimate.inference).plain_reason
    if estimate.inference in ESTIMAND_FLOOR_STATUSES and estimate.deciding:
        return " ".join([*_sparse_coefficient(estimate), plain])
    return plain


def _sparse_coefficient(estimate: ParameterEstimate) -> list[str]:
    """What the sparse-arm label says of a coefficient whose cluster-floor status outranks it."""
    if any(part.sparse for part in estimate.deciding):
        return [vocabulary.SPARSE_ROWS]
    if ARM_COUNT_UNAVAILABLE_REASON in estimate.support.reason:
        return [vocabulary.SPARSE_ARM_UNCOUNTED]
    if str(status_record(SPARSE_ARM_STATUS).shown_reason) in estimate.support.reason:
        return [vocabulary.SPARSE_ARM_PROJECTION]
    return []


def plain_support_reason(reason: str) -> str:
    """A support reason with the library's row and roadmap ids taken out.

    Parameters
    ----------
    reason : str
        An estimate's ``support.reason``.

    Returns
    -------
    str
        The same facts in words a reader of the analysis can use.
    """

    def qualifier_words(name: str) -> str:
        if name in vocabulary.SUPPORT_QUALIFIERS:
            return vocabulary.SUPPORT_QUALIFIERS[name]
        # A longitudinal fit's other qualifiers name each treatment and censoring factor it
        # declares known by role and node (``known_censoring@2``), or estimates beside declared
        # ones (``estimated_censoring@1``); the ids would mean nothing to a reader.
        return vocabulary.SUPPORT_KNOWN_FACTORS

    def axis_words(axis: str) -> str:
        options = re.fullmatch(r"options \(([^)]*)\)", axis)
        if options is not None:
            # Keep the differing settings by name, so the reader can find the keyword to change.
            # A setting of the data, such as the cluster sizes, reads in words of its own, and
            # so does a split count, whose value the reason's own sentence gives.
            names = [name.strip() for name in options[1].split(" and ") if name.strip()]
            plain = vocabulary.SUPPORT_OPTIONS
            data = [
                plain[name.partition("=")[0]] for name in names if name.partition("=")[0] in plain
            ]
            rest = [name for name in names if name.partition("=")[0] not in plain]
            if rest:
                data.append(f"{vocabulary.SUPPORT_AXES['options']} ({' and '.join(rest)})")
            return " and ".join(data)
        missing = re.fullmatch(r"missing \(([^)]*)\)", axis)
        if missing is not None:
            structures = [
                vocabulary.SUPPORT_MISSING.get(name.strip(), name.strip())
                for name in missing[1].split(" and ")
                if name.strip()
            ]
            return " and ".join(structures) or vocabulary.SUPPORT_AXES["missing"]
        named = re.fullmatch(r"qualifiers \(([^)]*)\)", axis)
        if named is None:
            return vocabulary.SUPPORT_AXES.get(axis, axis)
        words = dict.fromkeys(
            qualifier_words(name.strip()) for name in named[1].split(" and ") if name.strip()
        )
        return " and ".join(words) or vocabulary.SUPPORT_AXES["qualifiers"]

    def nearest(match: re.Match[str]) -> str:
        axes = [axis_words(axis) for axis in match[1].split(", ")]
        return f"The nearest validated kind of fit differs in {', '.join(axes)}."

    # The labels a user gave the arms are quoted, and may read like a row id (``"A1"``).
    quoted: list[str] = []

    def keep(match: re.Match[str]) -> str:
        quoted.append(match[0])
        return f"\x00{len(quoted) - 1}\x00"

    reason = _QUOTED.sub(keep, reason)
    text = re.sub(
        r"Nearest row: \S+(?: \([^)]*\))?, differing on ([^.]*)\.", nearest, without_roadmap(reason)
    )
    text = text.replace("covers this configuration", "covers this kind of fit")
    text = re.sub(
        r"\bRow \S+ (licenses|measured|did not measure|has no calibration)",
        r"The validation study \1",
        text,
    )
    # Drop the whole provenance sentence before stripping individual row ids.
    text = re.sub(r"\bInput rows are [\w.-]+(?:, [\w.-]+)*\.", "", text)
    text = text.replace("registered study", "validation study")
    text = _ID.sub("", text)
    text = re.sub(r"\(\s*[,;]?\s*\)", "", text)
    text = re.sub(r"\s{2,}", " ", text).replace(" .", ".").strip()
    return re.sub(r"\x00(\d+)\x00", lambda match: quoted[int(match[1])], text)


#: The degrees of freedom a df cell prints in full; at this many and above it reads "250+".
DF_SHOWN_BELOW: float = 250.0


def _band_reason(reason: str) -> str:
    """Collapse adjacent copies of a joint explanation without merging distinct members."""
    text = plain_support_reason(reason)
    # A period followed by a space ends a sentence, except inside a quoted label.
    # Keep the punctuation so that a count of 38 never matches the start of 38.5.
    sentences = []
    start = 0
    for match in re.finditer(rf"{_QUOTED.pattern}|\. ", text):
        if match[0] == ". ":
            sentences.append(text[start : match.end() - 1])
            start = match.end()
    sentences.append(text[start:])

    # A member may repeat the band's reason before giving its own details. Only
    # skip an exact copy of the immediately preceding sentence or group of sentences.
    shown: list[str] = []
    last: dict[str, int] = {}
    index = 0
    while index < len(sentences):
        sentence = sentences[index]
        if sentence in last:
            previous = last[sentence]
            size = len(shown) - previous
            if shown[previous:] == sentences[index : index + size]:
                index += size
                continue
        last[sentence] = len(shown)
        shown.append(sentence)
        index += 1
    return " ".join(shown)


def band_coverage_note(support: Support, count: int, level: str) -> str:
    """Describe the joint coverage target and any gap in its evidence.

    Parameters
    ----------
    support : Support
        The joint record, independent of the marginal labels.
    count : int
        Number of rows in the returned band.
    level : str
        Nominal confidence level as a percentage.

    Returns
    -------
    str
        The opening text of the simultaneous bands note.
    """
    if support.label == vocabulary.EXPERIMENTAL:
        return vocabulary.NOTE_TEXTS["experimental_joint_coverage"].format(
            count=count, level=level, reason=_band_reason(support.reason)
        )
    return vocabulary.NOTE_TEXTS["simultaneous_bands"].format(count=count, level=level)


def df_cell(estimate: ParameterEstimate) -> Cell:
    """The df cell of one estimate's row.

    The t reference's degrees of freedom on a clustered estimate (capped by the leverage
    correction when the estimate carries one), the skew-widened or curve t's degrees of
    freedom to one decimal (``250+`` from 250 up) on an unclustered estimate of a continuous
    outcome, on one that declares ``skew_interval`` or under the leverage correction, and
    ``normal`` otherwise.

    Parameters
    ----------
    estimate : ParameterEstimate
        The estimate.

    Returns
    -------
    Cell
        The cell.
    """
    reference = estimate._capped_reference()
    if reference is not None:
        # A whole reference df prints as an integer; a leverage cap below it, to one decimal.
        df = float(reference)
        return Cell(reference, str(int(df)) if df.is_integer() else f"{df:.1f}")
    if (
        estimate.reads_skew_t
        or estimate.curve_t_reference
        or estimate.leverage is not None
        or estimate.deciding_df is not None
    ) and estimate.effective_df is not None:
        df = float(estimate.effective_df)
        return Cell(df, f"{df:.1f}" if df < DF_SHOWN_BELOW else f"{DF_SHOWN_BELOW:.0f}+")
    return Cell(None, "normal")


def cluster_population_note(estimates: Mapping[str, Any]) -> Note | None:
    """The note on the population of clusters, for the rows whose interval carries the condition.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The rows, in report order.

    Returns
    -------
    Note or None
        One statement per count of sampled clusters, with the share of a kind of cluster that 1
        in 20 such samples miss. Rows whose arms are not known print the condition without a
        number. ``None`` when no row carries it.
    """
    groups: dict[SampledClusters | None, list[str]] = {}
    for name, estimate in estimates.items():
        if estimate.supplies_inference and CLUSTER_POPULATION in estimate.support.reason:
            groups.setdefault(estimate.sampled_clusters, []).append(name)
    if not groups:
        return None
    # The rows without a count come last, so the limit sentence follows the percentages.
    unnumbered = groups.pop(None, None)
    sentences = []
    for sampled, names in groups.items():
        assert sampled is not None
        listed = vocabulary.EVERY_ROW if len(names) == len(estimates) > 3 else _names(names)
        sentences.append(
            vocabulary.NOTE_TEXTS["cluster_population"].format(
                names=listed,
                clusters=vocabulary.SAMPLED_CLUSTERS[sampled.group].format(count=sampled.count),
                share=f"{100.0 * absent_cluster_share(sampled.count):.1f}%",
                absent=vocabulary.ABSENT_SAMPLES,
            )
        )
    if groups:
        sentences.append(
            vocabulary.NOTE_TEXTS["cluster_population_limit"].format(
                **vocabulary.RARE_CLUSTER_READING
            )
        )
    if unnumbered:
        every = len(unnumbered) == len(estimates) > 3
        listed = vocabulary.EVERY_ROW if every else _names(unnumbered)
        sentences.append(f"{listed}: {CLUSTER_POPULATION}")
    return note("cluster_population", " ".join(sentences))


def copies_with_no_allowance(estimate: Any) -> bool:
    """Whether a contrast of the optimal rule's value is 0 with an interval of ``[0, 0]``.

    Every learned rule then gave the comparator's treatment to every row, and no fold's effect
    left an allowance.
    """
    return bool(
        estimate.regret is not None
        and estimate.regret.total == 0.0
        and estimate.std_error == 0.0
        and estimate.psi == 0.0
    )


def _regret_note(estimates: Mapping[str, Any]) -> Note:
    """The note of what intervals add for the regret of the learned rules.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The rows with a positive allowance or an unsettled share above 0
        (:attr:`~cleverly.inference.ParameterEstimate.regret`).

    Returns
    -------
    Note
        For each row, the amount at each end, the same in standard errors on the reported
        scale, and the share of rows on which the rule could go either way.
    """
    parts = []
    for name, estimate in estimates.items():
        record = estimate.regret
        spread = float(estimate.std_error) * abs(estimate.reported_slope)
        in_errors = math.isfinite(spread) and spread > 0.0
        ends = " and ".join(
            f"{amount:.2g}"
            + (f" ({amount / spread:.2f} standard errors)" if in_errors else "")
            + f" at the {end} end"
            for end, amount in (("lower", record.below), ("upper", record.above))
            if amount > 0.0
        )
        parts.append(f"{name} {ends or '0'}, unsettled on {record.unsettled:.0%} of the rows")
    return note(
        "regret_allowance", vocabulary.NOTE_TEXTS["regret_allowance"].format(rows="; ".join(parts))
    )


def experimental_reason_lines(estimates: Mapping[str, Any]) -> list[str]:
    """One line for each reason that estimates of a report are experimental.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report.

    Returns
    -------
    list of str
        The lines. A line names its estimates unless its reason holds for all of them.
    """
    reasons: dict[str, list[str]] = {}
    for name, estimate in estimates.items():
        if estimate.support.label == vocabulary.EXPERIMENTAL and estimate.support.reason:
            reasons.setdefault(estimate.support.reason, []).append(name)
    lines = []
    for reason, names in reasons.items():
        subject = "the rows are"
        if len(names) < len(estimates):
            subject = f"{', '.join(names)} {'is' if len(names) == 1 else 'are'}"
        lines.append(f"Why {subject} experimental: {additional_support_reason(reason)}")
    return lines


def _reads_clusters(estimate: ParameterEstimate) -> bool:
    """Whether the clusters, and not the rows, set the degrees of freedom of a leverage record."""
    return estimate.leverage is not None and estimate.leverage.cluster_df is not None


def estimates_table(
    estimates: Mapping[str, Any],
    *,
    level: float,
    without_split_spread: Mapping[str, float] | None = None,
    skew_cause: str = "a skewed outcome",
) -> tuple[SummaryTable, list[Note]]:
    """The estimates table of a result and the notes its rows need.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The rows, in report order.
    level : float
        The confidence level of the intervals, such as ``0.95``.
    without_split_spread : mapping of str to float or None, default=None
        On a repeated projection fit, each coefficient's standard error without the spread
        between splits (``TMLEResult.se_without_displacement``), printed in a column after
        the standard error.  Rows it does not name, and rows that supply no inference,
        print the missing mark there.
    skew_cause : str, default="a skewed outcome"
        What skews the estimates' influence curves, which the ``skew_widened`` note names.

    Returns
    -------
    tuple
        The table (``kind="estimates"``) and the notes: ``no_inference``,
        ``experimental``, ``spread_scale``, ``regret_allowance`` and ``t_reference``, each only
        when it applies.
    """
    items = list(estimates.items())
    inferential = {
        name: display_status(estimate.inference) == "influence_curve" for name, estimate in items
    }
    whole_diagnostic = not any(inferential.values())
    t_reference = any(estimate.stamped_df is not None for _, estimate in items)
    static_rr = [
        name
        for name, estimate in items
        if inferential[name] and estimate._static_rr and estimate.reads_skew_t
    ]
    skewed = [
        name
        for name, estimate in items
        if inferential[name]
        and not estimate._static_rr
        and estimate.reads_skew_t
        and estimate.effective_df is not None
    ]
    curve_t = [
        name
        for name, estimate in items
        if inferential[name]
        and (estimate.curve_t_reference or estimate.leverage is not None)
        and estimate.effective_df is not None
        # Where the cluster or replicate df binds, the rows do not set the reference.
        and (estimate.reference_df is None or estimate.effective_df < estimate.reference_df)
    ]
    items_by_name = dict(items)
    # The df column shows when a df is small enough to matter: a t reference, or a
    # skew-widened t below DF_SHOWN_BELOW degrees of freedom.
    df_column = t_reference or any(
        float(items_by_name[name].effective_df) < DF_SHOWN_BELOW for name in (*skewed, *curve_t)
    )
    experimental = [
        name for name, estimate in items if estimate.support.label == vocabulary.EXPERIMENTAL
    ]
    spreads = [
        estimate.std_error if inferential[name] else estimate.plugin_std_error
        for name, estimate in items
    ]
    decimals = decimals_for(spreads)

    def num(value: float) -> Cell:
        return Cell(float(value), number_text(value, decimals))

    rows: list[tuple[Cell, ...]] = []
    if whole_diagnostic:
        status = items[0][1].inference
        spread_label = vocabulary.SPREAD_LABELS[
            spread_name("std_err", cast("InferenceStatus", status))
        ]
        columns: list[str] = ["", vocabulary.ESTIMATE, spread_label]
        for name, estimate in items:
            rows.append((Cell(name, name), num(estimate.psi), num(estimate.plugin_std_error)))
    else:
        columns = [
            "",
            vocabulary.ESTIMATE,
            vocabulary.SPREAD_LABELS["std_err"],
            vocabulary.interval_label(level),
            vocabulary.P_VALUE,
            *([vocabulary.DF] if df_column else []),
        ]
        # A mixed reference table needs room for both "normal" and the
        # support label. Keep every decimal of both interval endpoints.
        compact = (
            df_column
            and experimental
            and any(
                inferential[name] and df_cell(estimate).value is None for name, estimate in items
            )
        )
        extra = dict(without_split_spread or {})
        if extra:
            columns.insert(3, vocabulary.SPREAD_LABELS["se_without_displacement"])
        for name, estimate in items:
            if not inferential[name]:
                missing = Cell(None, vocabulary.MISSING)
                rows.append(
                    (
                        Cell(name, name + vocabulary.NO_INFERENCE_MARK),
                        num(estimate.psi),
                        missing,
                        *([missing] if extra else []),
                        missing,
                        missing,
                        *([missing] if df_column else []),
                    )
                )
                continue
            low, high = estimate.ci
            interval = f"[{number_text(low, decimals)}, {number_text(high, decimals)}]"
            if compact:
                interval = re.sub(r"\b0\.", ".", interval.replace(", ", ","))
            rows.append(
                (
                    Cell(name, name),
                    num(estimate.psi),
                    num(estimate.std_error),
                    *(
                        [num(extra[name]) if name in extra else Cell(None, vocabulary.MISSING)]
                        if extra
                        else []
                    ),
                    Cell((float(low), float(high)), interval),
                    # A transformed estimate whose default null has no value on its
                    # scale has no default test, and prints none.
                    Cell(float(pvalue := estimate._reported_pvalue()), pvalue_text(pvalue)),
                    *([df_cell(estimate)] if df_column else []),
                )
            )
    if experimental:
        columns.append(vocabulary.SUPPORT)
        rows = [
            (
                *row,
                Cell(
                    estimate.support.label,
                    vocabulary.EXPERIMENTAL
                    if estimate.support.label == vocabulary.EXPERIMENTAL
                    else "",
                ),
            )
            for row, (_, estimate) in zip(rows, items, strict=True)
        ]
    table = SummaryTable(tuple(columns), tuple(rows), kind="estimates")

    notes: list[Note] = []
    withheld: dict[str, list[str]] = {}
    for name, estimate in items:
        if not inferential[name]:
            withheld.setdefault(estimate.inference, []).append(name)
    if withheld:
        sentences = []
        for status, names in withheld.items():
            record = status_record(status)
            reason = record.plain_reason
            if status in _CLUSTER_COUNT_STATUSES:
                reason += _cluster_counts(names, estimates)
            label = vocabulary.SPREAD_LABELS[
                spread_name("std_err", cast("InferenceStatus", status))
            ]
            if whole_diagnostic:
                sentences.append(
                    vocabulary.NOTE_TEXTS["no_inference"].format(
                        names=_names(names), reason=reason, label=label
                    )
                )
            else:
                listed = ", ".join(
                    f"{name} {number_text(estimates[name].plugin_std_error, decimals)}"
                    for name in names
                )
                sentences.append(
                    vocabulary.NOTE_TEXTS["no_inference_row"].format(
                        names=_names(names),
                        reason=reason,
                        label=label,
                        spreads=listed,
                    )
                )
        notes.append(note("no_inference", " ".join(sentences)))
    overlap_note = "poor_overlap not checked. No expected count exists."
    if any(overlap_note in getattr(e, "assumptions", ()) for _, e in items):
        notes.append(note("interval_assumptions", overlap_note))
    qualifications: dict[str, list[str]] = {}
    for name, estimate in items:
        for text in outcome_conditions(estimate.support.reason):
            qualifications.setdefault(text, []).append(name)
    tail = qualifications.pop(UNDECLARED_BOUNDS, [])
    if experimental:
        sentences = []
        shown: dict[tuple[str, str], list[str]] = {}
        generic: list[str] = []
        flags: dict[str, list[str]] = {}
        for name in experimental:
            item = estimates[name]
            level_texts = [
                m.sentence() for m in getattr(item, "cautions", ()) if m.level_outcome is not None
            ]
            if level_texts:
                flags.setdefault(" ".join(level_texts), []).append(name)
                continue
            if flag := getattr(item, "_flag", ""):
                flags.setdefault(flag, []).append(name)
                if item.support._ordinary.label != vocabulary.EXPERIMENTAL:
                    continue
            status = item.inference
            if is_labelled(status) and inferential[name]:
                shown.setdefault((status, plain_status_reason(estimates[name])), []).append(name)
            else:
                generic.append(name)
        for (status, plain), names in shown.items():
            if status not in ESTIMAND_FLOOR_STATUSES:
                counts = (
                    _cluster_counts(names, estimates) if status in _CLUSTER_COUNT_STATUSES else ""
                )
                sentences.append(f"{_names(names)}: {plain}{counts}")
                continue
            # Each estimate's own floor and, when no study sets it, the reason (X54 (l)).
            floors: dict[tuple[int | None, str | None], list[str]] = {}
            for name in names:
                key = (estimates[name].estimand_floor, estimates[name].floor_reason)
                floors.setdefault(key, []).append(name)
            for (floor, why), group in floors.items():
                detail = "" if floor is None else f" (floor {floor} clusters"
                if detail:
                    detail += f"; {why})" if why else ")"
                sentences.append(f"{_names(group)}: {plain}{detail}")
        for flag, names in flags.items():
            sentences.append(f"{_names(names)}: {flag}")
        by_kind: dict[str, list[str]] = {}
        for name in generic:
            by_kind.setdefault(reason_kind(estimates[name].support._ordinary.reason), []).append(
                name
            )
        for kind, names in by_kind.items():
            # A long list that names every row says less than "every row".
            listed = vocabulary.EVERY_ROW if len(names) == len(items) > 3 else _names(names)
            sentences.append(vocabulary.EXPERIMENTAL_REASONS[kind].format(names=listed))
        if any("submodel_alpha" in estimates[name].support.reason for name in experimental):
            sentences.append(vocabulary.SUBMODEL_ALPHA_NOTE)
        if tail:
            sentences.append(f"{_names(tail)}: {UNDECLARED_BOUNDS}")
        with_interval = any(inferential[name] for name in experimental)
        sentences.append(
            vocabulary.NOTE_TEXTS["experimental"].format(
                what="the interval" if with_interval else "them"
            )
        )
        notes.append(note("experimental", " ".join(sentences)))
    if qualifications:
        text = " ".join(f"{_names(names)}: {body}" for body, names in qualifications.items())
        notes.append(note("outcome_assumption", text))
    population = cluster_population_note(dict(items))
    if population is not None:
        notes.append(population)
    for text, code in {POLICY_TIE: "policy_tie", **RULE_CONDITIONS}.items():
        ruled = [
            name
            for name, estimate in items
            if inferential[name] and text in estimate.support.reason
        ]
        if ruled:
            notes.append(note(code, f"{_names(ruled)}: {text}"))
    ratio = [
        name for name, estimate in items if estimate.scale == "ratio" and estimate.transform is None
    ]
    transformed = [name for name, estimate in items if estimate.transform is not None]
    if (ratio or transformed) and not whole_diagnostic:
        sentences = []
        if ratio:
            sentences.append(vocabulary.NOTE_TEXTS["spread_scale"].format(names=_names(ratio)))
        if transformed:
            sentences.append(
                vocabulary.NOTE_TEXTS["spread_scale_transform"].format(names=_names(transformed))
            )
        notes.append(note("spread_scale", " ".join(sentences)))
    range_logit = [
        name
        for name, estimate in items
        if inferential[name] and estimate.interval_scale == "range_logit"
    ]
    if range_logit:
        notes.append(
            note(
                "interval_scale",
                vocabulary.NOTE_TEXTS["interval_scale"].format(names=_names(range_logit)),
            )
        )
    sentences = []
    if static_rr:
        sentences.append(
            f"For {_names(static_rr)}, few rows of one arm without the outcome can skew "
            "the log risk ratio. The interval widens one side and the test inverts it."
        )
    if skewed:
        if any(
            items_by_name[name]._adaptive_checked
            or items_by_name[name]._contrast
            or (
                items_by_name[name]._split_added is not None
                and not items_by_name[name]._split_implicit
            )
            for name in skewed
        ):
            skew_cause = "a small number of outcomes that decide the contrast"
        elif any(
            items_by_name[name]._difference_arms() or items_by_name[name]._split_added is not None
            for name in skewed
        ):
            skew_cause = "overlap or strong correlation between the two means"
        text = "skew_widened" if df_column else "skew_widened_large_df"
        sentences.append(
            vocabulary.NOTE_TEXTS[text].format(
                names=_names(skewed), df_floor=f"{DF_SHOWN_BELOW:.0f}", cause=skew_cause
            )
        )
    if sentences:
        notes.append(note("skew_widened", " ".join(sentences)))
    if curve_t and df_column:
        by_cluster = [name for name in curve_t if _reads_clusters(estimates[name])]
        by_row = [name for name in curve_t if name not in by_cluster]
        sentences = [
            vocabulary.NOTE_TEXTS[key].format(names=_names(names), df_floor=f"{DF_SHOWN_BELOW:.0f}")
            for key, names in (("curve_t", by_row), ("curve_t_clusters", by_cluster))
            if names
        ]
        notes.append(note("curve_t", " ".join(sentences)))
    mover = [
        name for name, estimate in items if inferential[name] and estimate.interval_scale == "mover"
    ]
    if mover:
        notes.append(note("mover", vocabulary.NOTE_TEXTS["mover"].format(names=_names(mover))))
    allowed = {
        name: estimate
        for name, estimate in items
        if inferential[name]
        and estimate.regret is not None
        # An amount of 0 with unsettled rows is the case where the 0 says least.
        and (estimate.regret.total > 0.0 or estimate.regret.unsettled > 0.0)
    }
    if allowed:
        notes.append(_regret_note(allowed))
    copied = [
        name for name, estimate in items if inferential[name] and copies_with_no_allowance(estimate)
    ]
    if copied:
        notes.append(
            note(
                "regret_copied", vocabulary.NOTE_TEXTS["regret_copied"].format(names=_names(copied))
            )
        )
    if t_reference:
        # A replicate fit's reference is its design df, which no cluster count sets (X2).
        replicate = replicate_reference_note(dict(items))
        notes.append(
            note(
                "t_reference",
                replicate
                if replicate is not None
                else vocabulary.NOTE_TEXTS["t_reference"].format(threshold=FEW_CLUSTER_THRESHOLD)
                if any(e.n_clusters < e.n or e.reference_df is not None for _, e in items)
                else DECIDING_ROWS_NOTE,
            )
        )
    return table, notes
