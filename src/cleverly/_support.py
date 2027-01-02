"""The support label, the key a fit is classified by, and the phase-1 record switch.

A fit is *supported* when a registered study covers its configuration, and *experimental*
otherwise. This module holds the pieces of that decision that do not depend on any fitted
estimate: the :class:`Support` record, the :class:`SupportKey` read from an estimator and its
data before any learner runs, :func:`classify`, which matches a key against the registered rows, and
:func:`combine_support`, which says what a derived estimate carries.

A fit classifies itself before any learner runs. :func:`support_for` then computes what each
estimate carries from the classification, the estimate's final status and its reference. The
record switch is a measurement aid. When the environment variable
:data:`RECORD_ENVIRONMENT_VARIABLE` names a directory, each classification and each refusal site
that a later change will move appends one JSON line to ``<directory>/<pid>.jsonl``. The switch
changes no output.

The module imports the standard library, :mod:`cleverly._refusal`,
:mod:`cleverly._design_width` and :mod:`cleverly._inference_status` at module level. The key
readers import the cluster counter inside the function, so the estimate classes can import this
module without a cycle.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Concatenate, Final, Literal, ParamSpec, TypeVar

import numpy as np

from ._design_width import (
    DesignWidth,
    G14Scope,
    RegressionWidth,
    design_width,
    design_width_reason,
    open_regressions,
    regression_width_reason,
)
from ._inference_status import (
    ARM_COUNT_UNAVAILABLE_REASON,
    CONSTANT_OUTCOME_REASON,
    FEW_CLUSTER_THRESHOLD,
    REPLICATE_DF_FLOOR,
    SPARSE_ARM_STATUS,
    SPARSE_ROWS_REASON,
    STACKED_MEASURED_G_BOUNDS,
    STATUS_RECORDS,
    UNSEEN_HISTORY_STATUS,
    cluster_interval_floor,
    longitudinal_floor_family,
    measured_truncation,
    point_floor_family,
    supplies_inference,
)
from ._refusal import Refusal
from .data.known_mechanism import (
    divides_by_declaration,
    estimates_declared_tilt,
    tilts_node_declarations,
)
from .utils.text import distinct_texts

if TYPE_CHECKING:
    from .inference import ParameterEstimate
    from .interventions.policy import _PolicyMap

_P = ParamSpec("_P")
_T = TypeVar("_T")

__all__ = [
    "ADAPTIVE_IN_SAMPLE_REASON",
    "ADAPTIVE_NUISANCE",
    "ADAPTIVE_UNMEASURED_REASON",
    "CLUSTER_COUNT",
    "CLUSTER_SIZE",
    "DEFAULT_BAND_OPTION",
    "IN_SAMPLE_ADAPTIVE",
    "IN_SAMPLE_ADAPTIVE_REASON",
    "KEY_AXES",
    "LEARNER_FAMILY_MARKER",
    "NO_FOLD_COVARIANCE",
    "NUISANCE_FLOOR_ALTERNATIVE",
    "NUISANCE_FLOOR_OPENING",
    "POLICY_BREAKPOINT_REASON",
    "POLICY_MAP_ALTERNATIVE",
    "POLICY_MAP_OPENING",
    "POLICY_UNBOUNDED_REASON",
    "POLICY_UNCHECKED_REASON",
    "RANGE_OPTIONS",
    "RECORD_ENVIRONMENT_VARIABLE",
    "REGIMEN_KINDS",
    "RIESZ_OPTION_VALUES",
    "SCORE_ALTERNATIVE",
    "SCORE_OPENING",
    "SEPARATION_OPENING",
    "SOFT_QUALIFIERS",
    "STUDIED_NUISANCE_BOUND",
    "TRUNCATION_ALTERNATIVE",
    "TRUNCATION_LONGITUDINAL_ALTERNATIVE",
    "TRUNCATION_OPENING",
    "T_BAND_OPTION",
    "UNCLASSIFIED",
    "UNMEASURED_BAND_OPTION",
    "UNMEASURED_TRUNCATION",
    "ArmTargets",
    "BandOption",
    "BandShape",
    "Classification",
    "Descriptor",
    "Kind",
    "MeasuredTarget",
    "Preflight",
    "Support",
    "SupportKey",
    "SupportLabel",
    "SupportRow",
    "Target",
    "TargetInterval",
    "TargetStatistic",
    "adaptive_nuisance",
    "adaptive_nuisance_shortfall",
    "arm_targets",
    "band_shape",
    "before_target_check",
    "blip_key",
    "classify",
    "classify_blip_fit",
    "classify_key",
    "classify_longitudinal_fit",
    "classify_point_fit",
    "classify_structural_fit",
    "cluster_imbalance",
    "combine_support",
    "custom_contrast_reason",
    "declares_targets",
    "default_library_learner",
    "density_bins_reading",
    "density_learner_kind",
    "donsker",
    "few_event_reason",
    "fit_imbalance",
    "floor_reason",
    "for_estimate",
    "in_sample_learned_rule_learners",
    "is_nuisance_floor_condition",
    "is_policy_map_condition",
    "is_score_condition",
    "is_truncation_condition",
    "kept_conditions",
    "learner_family",
    "longitudinal_bound_reason",
    "longitudinal_key",
    "longitudinal_policy_maps",
    "longitudinal_score_reason",
    "longitudinal_truncation",
    "measured_imbalance",
    "nuisance_class",
    "nuisance_family",
    "nuisance_floor_reason",
    "option_covered",
    "options_covered",
    "point_key",
    "point_nuisance_floor",
    "point_policy_maps",
    "point_truncation",
    "policy_map_kind",
    "policy_map_reason",
    "qualify_derived",
    "qualify_target",
    "range_reason",
    "record_fit",
    "record_refusal_site",
    "recording_directory",
    "records_off",
    "regimen_kinds",
    "regimen_tilt_measures",
    "registered_rows",
    "replay_support",
    "resolved_fold_covariance",
    "resolved_policy_maps",
    "riesz_options",
    "riesz_policy_form",
    "score_reason",
    "structural_key",
    "support_for",
    "truncation_reason",
    "uncounted_arm_reasons",
    "with_floor_condition",
    "with_reference_advice",
    "with_score_condition",
    "with_separation_condition",
    "without_truncation",
]

#: The environment variable that turns the phase-1 record on. Its value is a directory.
RECORD_ENVIRONMENT_VARIABLE: Final[str] = "CLEVERLY_SUPPORT_RECORD"

SupportLabel = Literal["supported", "experimental"]

#: What a support row can license for an estimate: a point estimate, a Wald interval on the
#: normal or the t reference, a simultaneous band, a percentile bootstrap interval, a BCa
#: bootstrap interval, a studentized bootstrap sup-t band, a derived estimate, a Wald
#: interval at the larger of the influence-curve and policy-weighted variances
#: (``variance="policy_weighted"``, :mod:`cleverly.inference.policy`), or the Wald interval
#: of a restricted mean of a binned survival curve: of one regimen's restricted mean
#: (``"restricted_mean"``) or of the difference of two regimens' restricted means
#: (``"restricted_mean_difference"``). A derived estimate is a ratio, a contrast or an
#: E-value built from estimates of one fit. A restricted mean has its own kinds because a
#: cell that measured it licenses it without licensing every ratio and contrast, and because
#: a common bias of two arms cancels in their difference, so a difference cell does not
#: license a level. No row lists a hypothesis-test kind, because a test statistic is the
#: ``wald`` interval read against a null and carries the support of that interval.
Kind = Literal[
    "point",
    "wald",
    "wald_t",
    "band",
    "bootstrap",
    "bootstrap_bca",
    "bootstrap_band",
    "derived",
    "wald_policy",
    "restricted_mean",
    "restricted_mean_difference",
]


@dataclass(frozen=True)
class Support:
    """What the package states about the evidence behind one estimate.

    Parameters
    ----------
    label : {"supported", "experimental"}
        ``"supported"`` when a registered study covers the configuration.
    reason : str
        Whole sentences that say why.
    evidence : tuple of str
        Study slugs when supported, and roadmap ids when experimental.
    row : str or None
        The id of the support row that matched, or ``None``.
    limits : tuple of str
        The stated limits of the row and its assumptions.
    derives : tuple of str
        The derived quantities a supported record without a row licenses, such as
        ``"risk ratio"`` (:func:`combine_support`). A record with a row leaves it empty, because
        its row lists the kinds it licenses.
    row_record : Support or None
        The record before the target check (:func:`qualify_target`), when that check changed
        it, else ``None``. On a longitudinal fit the check changes supported records only, and
        on a point fit it also adds its reason to an experimental one. A quantity that the row
        measured on its own, such as a restricted mean or a ratio, is combined from these
        records and not from the checked ones (:func:`before_target_check`). Each later
        condition of the label, such as a truncated replay, applies to this record too.
    width : WidthLayer or None
        The wide regressions of a longitudinal estimate, which lie over the record and are no
        part of it (:func:`with_width`). Two records that differ in this alone are equal.
    """

    label: SupportLabel
    reason: str
    evidence: tuple[str, ...] = ()
    row: str | None = None
    limits: tuple[str, ...] = ()
    derives: tuple[str, ...] = ()
    row_record: Support | None = field(default=None, repr=False)
    width: WidthLayer | None = field(default=None, repr=False, compare=False)
    _before_flag: Support | None = field(default=None, repr=False, compare=False, kw_only=True)

    @property
    def _ordinary(self) -> Support:
        """The record checked and combined before displaying a hidden-variance flag."""
        return self if self._before_flag is None else self._before_flag

    def _with_flag(self, reason: str) -> Support:
        if not reason:
            return self._ordinary
        return replace(experimental_for(self._ordinary, reason), _before_flag=self._ordinary)


@dataclass(frozen=True)
class WidthLayer:
    """The width of the regressions behind a longitudinal estimate, over its support record.

    A row can answer a wide regression for one kind of interval and not for another, and a
    contrast, a restricted mean or a band is built later from the records of its inputs. So the
    record keeps the ratios, and each step that rebuilds or combines records works on the record
    without its width sentence and writes the width last, for the kind of the new estimate.

    Parameters
    ----------
    ratios : tuple of RegressionWidth
        Every ratio past its limit that the estimate reads, before any studied design.
    kind : str
        The :data:`Kind` the sentence was written for.
    interval : str
        The :data:`TargetInterval` the estimate shows, ``"point"`` for one that shows none.
    base : Support or None
        The record without the width sentence, or ``None`` when no sentence was written.
    scope : G14Scope or None
        The three-arm target and the result of checking both fits.
    """

    ratios: tuple[RegressionWidth, ...]
    kind: Kind
    interval: TargetInterval
    base: Support | None = None
    scope: G14Scope | None = None


#: The support of an estimate built outside a classified fit.
UNCLASSIFIED: Final[Support] = Support(
    "experimental", "This estimate was built outside a classified fit."
)


def without_width(record: Support) -> Support:
    """``record`` without the width of the regressions it reads, and with all else it states."""
    layer = record.width
    if layer is None:
        return record
    return replace(record, width=None) if layer.base is None else layer.base


def with_width(
    record: Support,
    ratios: Sequence[RegressionWidth],
    kind: Kind,
    interval: TargetInterval,
    scope: G14Scope | None = None,
) -> Support:
    """``record``, experimental when the estimate reads a regression too wide for its rows.

    With :func:`without_width` it is the only function that writes the width of a longitudinal
    estimate. A ratio that a studied design of the fit's row answers for this kind and interval is
    left out, and the largest of the rest is named.

    Parameters
    ----------
    record : Support
        The record of the estimate, after every other condition.
    ratios : sequence of RegressionWidth
        The ratios past their limits that the estimate reads.
    kind : str
        The kind of the estimate.
    interval : {"wald", "policy", "percentile", "bca", "point"}
        The interval it shows. ``"point"`` keeps the ratios for a later estimate and writes
        nothing.
    scope : G14Scope or None
        The three-arm exception applies only to this estimate.

    Returns
    -------
    Support
        ``record`` when there is no ratio. Otherwise a record that holds the ratios, with the
        width sentence when one of them stays open.
    """
    record = without_width(record)
    if not ratios:
        return record
    if record.row != "G14.three_arm":
        scope = None
    layer = WidthLayer(tuple(ratios), kind, interval, scope=scope)
    unanswered = open_regressions(ratios, kind, interval, scope)
    if not unanswered:
        return replace(record, width=layer)
    sentence = regression_width_reason(unanswered, kind, interval)
    kept = (
        (sentence, *kept_conditions(record))
        if record.label == "supported"
        else (_joined_reasons([record.reason, sentence], [record]),)
    )
    return replace(
        record,
        label="experimental",
        reason=" ".join(kept),
        evidence=record.evidence if record.label == "experimental" else (),
        derives=(),
        width=replace(layer, base=record),
    )


def under_width(
    step: Callable[Concatenate[Support, _P], Support],
) -> Callable[Concatenate[Support, _P], Support]:
    """A step that changes the record of one estimate, made to work beneath its width.

    The step reads the record without its width, so a record that only its width made
    experimental still gets the step's own check, and the width is written again last.
    """

    @functools.wraps(step)
    def run(record: Support, /, *args: _P.args, **kwargs: _P.kwargs) -> Support:
        layer = record.width
        if layer is None:
            return step(record, *args, **kwargs)
        changed = step(without_width(record), *args, **kwargs)
        return with_width(changed, layer.ratios, layer.kind, layer.interval, layer.scope)

    return run


def joint_ratios(records: Iterable[Support]) -> tuple[RegressionWidth, ...]:
    """The wide regressions of several estimates, each once."""
    return _unique(
        item for record in records if record.width is not None for item in record.width.ratios
    )


#: A band configuration: the ``multiplier_kind`` that draws its critical value, the
#: ``band_scale`` its limits are built on and the ``band_reference`` each band is calibrated on.
BandOption = tuple[str, str, str]

#: The band configuration of a default fit: the Mammen multiplier, on the logit scale, with the
#: normal reference.  It is the configuration every registered band cell measures since
#: band-finite-sample.
DEFAULT_BAND_OPTION: Final[BandOption] = ("mammen", "logit", "normal")

#: The default band with ``band_reference="t"``: each estimate's critical value read on its own
#: Student t reference.  The study band-t-reference measures it on the rows of
#: ``_support_rows.T_BAND_CELLS``.
T_BAND_OPTION: Final[BandOption] = ("mammen", "logit", "t")

#: What a band is built over, beyond one unclustered, unweighted fit: ``"clustered"`` draws its
#: multipliers per cluster, ``"weighted"`` reads observation weights, and ``"repeated"`` takes
#: the median critical value over the draws of a cross-fitting split.  No registered cell
#: measures a ``"t"`` band of any shape but ``"plain"`` (:func:`band_support`).
BandShape = Literal["plain", "clustered", "weighted", "repeated"]

#: Why a band built with an option no row lists is experimental: band-finite-sample regenerated
#: every registered band cell with :data:`DEFAULT_BAND_OPTION`, so the Rademacher and normal
#: multipliers and ``band_scale="identity"`` keep no gated cell.
UNMEASURED_BAND_OPTION: Final[str] = "no registered study after band-finite-sample"

#: Why a derived estimate of inputs without a support row is experimental. A study may measure
#: the quantity; a record without a row cannot show it.
NO_ROW_DERIVED_REASON: Final[str] = (
    "This estimate's inputs name no registered support row, so their record does not establish "
    "that a study measured this derived quantity."
)

_TWO_ROWS_REASON: Final[str] = "This estimate combines estimates of two support rows."


def _unique(items: Iterable[_T]) -> tuple[_T, ...]:
    """The distinct items in first-seen order."""
    return tuple(dict.fromkeys(items))


UNDECLARED_BOUNDS: Final = (
    "No outcome bounds were declared. Rare costs or other extreme outcomes may be absent "
    "from this sample. The interval can miss the target even when observed skew is small. "
    "Check the outcome tails against independent evidence before relying on this interval."
)
BINARY_ASSUMPTION: Final = (
    "Binary inference applies only if the population outcome can take only 0 and 1. "
    "Observed zeros and ones cannot rule out unseen costs. If other values are possible, "
    "do not rely on this interval or its support label."
)
BOUNDS_ASSUMPTION: Final = (
    "Interval support requires true population bounds fixed independently of these data. "
    "A guessed range or the sample range cannot establish them. Rare costs inside the "
    "bounds may still be absent and the interval may miss the target."
)
CLUSTER_POPULATION: Final = (
    "A clustered interval assumes that the sampled clusters represent the population of "
    "clusters. A kind of cluster that responds differently may be absent, which the data "
    "cannot show, or drawn too few times. The interval can then miss the population effect, "
    "however many rows each cluster has."
)
POLICY_TIE: Final = (
    "The policy was chosen on the training rows of each fold. If the choice is between policies "
    "that are about equally good, the folds can choose different ones, and the interval can cover "
    "less than it says. In simulated examples a 95% interval covered as little as 87%."
)
RULE_SELECTION: Final = (
    "In at least one sample split, the rule learned from this sample gives at most 5% of the rows, "
    "by weight, another treatment than its most common one. If the sample led to such a rule by "
    "overrating that treatment, the value can be too high: in one simulation of a learned rule's "
    "value, 95% intervals covered about 87% on such samples."
)
RULE_ONE_TREATMENT: Final = (
    "The rule learned from this sample gives every row the same treatment. This is expected when "
    "one treatment is best for nearly everyone. If the best treatment differs between people, the "
    "value can be too high."
)
#: The conditions on the value of a one-sided learned rule, by the note code that prints each.
RULE_CONDITIONS: Final[Mapping[str, str]] = {
    RULE_SELECTION: "one_sided_rule",
    RULE_ONE_TREATMENT: "one_treatment_rule",
}
#: The tiers of ``SupportKey.dependence`` whose intervals read a sample of clusters. A
#: replicate design is none of them: its design, not a cluster sample, defines its population.
_CLUSTERED_TIERS: Final[frozenset[str]] = frozenset({"clustered", "t", "below_floor"})
#: The conditions that never set a label, so a caveat always states them apart.
_APART_CONDITIONS: Final = (CLUSTER_POPULATION, POLICY_TIE, *RULE_CONDITIONS)
_OUTCOME_CONDITIONS: Final = {
    ("gaussian", "unbounded"): UNDECLARED_BOUNDS,
    ("binomial",): BINARY_ASSUMPTION,
    ("gaussian", "bounded"): BOUNDS_ASSUMPTION,
}


def _outcome_condition(key: SupportKey) -> str | None:
    """Population outcome condition for ordinary point TMLE arm targets."""
    if (
        key.kind == "point"
        and key.engine == ("tmle",)
        and key.treatment == ("binary",)
        and key.family
        and key.family.issubset(_ARM_FAMILIES.values())
    ):
        return _OUTCOME_CONDITIONS.get(key.outcome)
    return None


def outcome_conditions(reason: str) -> tuple[str, ...]:
    """The outcome qualifications carried by a persisted or composed support reason."""
    return tuple(text for text in _OUTCOME_CONDITIONS.values() if text in reason)


def _cluster_condition(key: SupportKey, kind: Kind) -> str | None:
    """The condition on the sampled clusters, for every interval of a clustered fit.

    It qualifies the interval and never sets the label (X238). No cluster count and no
    statistic of the sample removes the failure it states, so it reads the design alone.
    """
    if kind != "point" and key.dependence in _CLUSTERED_TIERS:
        return CLUSTER_POPULATION
    return None


def support_conditions(reason: str) -> tuple[str, ...]:
    """Every standing condition a support reason carries: the outcome's, then the others."""
    return (
        *outcome_conditions(reason),
        *(text for text in _APART_CONDITIONS if text in reason),
    )


def without_cluster_condition(reason: str) -> str:
    """A support reason without the condition on the clusters, for a caller that states it apart."""
    return _without_text(reason, CLUSTER_POPULATION)


def _without_text(reason: str, text: str) -> str:
    """``reason`` without the sentence ``text``."""
    return reason.replace(f"{text} ", "").replace(text, "").strip()


def stated_support(support: Any) -> tuple[tuple[str, ...], str]:
    """What a caveat states about one record: its conditions, and why it is experimental.

    An outcome condition can be the only reason for an experimental label, so it stays in that
    reason. The conditions on the clusters and on a one-sided learned rule never set a label, so
    they are always stated apart.

    Parameters
    ----------
    support : Support
        The record, or any object with its ``label`` and ``reason``.

    Returns
    -------
    tuple of (tuple of str, str)
        The conditions to state on their own, and the reason of an experimental label, empty for
        a supported record.
    """
    conditions = support_conditions(support.reason)
    if support.label != "experimental":
        return conditions, ""
    apart = tuple(text for text in conditions if text in _APART_CONDITIONS)
    reason = support.reason
    for text in apart:
        reason = _without_text(reason, text)
    return apart, reason


def with_cluster_condition(support: Support) -> Support:
    """``support`` with the cluster condition stated once, before a closing rate sentence."""
    return _with_condition(support, CLUSTER_POPULATION)


def with_policy_tie(support: Support) -> Support:
    """``support`` with the condition on a policy chosen among near equals stated once."""
    return _with_condition(support, POLICY_TIE)


@under_width
def without_policy_tie(support: Support) -> Support:
    """``support`` without that condition, for an estimate that shows no interval it limits.

    The record before the target check loses it too, since other records are built from it.
    """
    if POLICY_TIE not in support.reason:
        return support
    before = support.row_record
    return replace(
        support,
        reason=_without_text(support.reason, POLICY_TIE),
        row_record=None if before is None else without_policy_tie(before),
    )


def rule_conditions(reason: str) -> tuple[str, ...]:
    """The members of :data:`RULE_CONDITIONS` that a support reason carries."""
    return tuple(text for text in RULE_CONDITIONS if text in reason)


def with_rule_condition(support: Support, text: str) -> Support:
    """``support`` with ``text``, one of :data:`RULE_CONDITIONS`, stated once.

    It qualifies the value and never sets the label: the coverage a study measured is an average
    over samples, those with a one-sided rule included.
    """
    return _with_condition(support, text)


@under_width
def _with_condition(support: Support, text: str) -> Support:
    """``support`` with ``text`` stated once, before a closing rate sentence."""
    if text in support.reason:
        return support
    bare = _without_rate_sentence(support.reason)
    rate = support.reason[len(bare) :]
    return replace(support, reason=f"{bare} {text}{rate}".strip())


def _joined_reasons(reasons: Iterable[str], records: Iterable[Support]) -> str:
    """Keep each standing condition once, including those of supported parents."""
    parts = list(reasons)
    conditions = _unique(
        text
        for reason in [*parts, *(r.reason for r in records)]
        for text in support_conditions(reason)
    )
    for text in conditions:
        parts = [part.replace(text, "").strip() for part in parts]
    return " ".join([*_unique(part for part in parts if part), *conditions])


def combine_support(
    supports: Iterable[Support],
    kind: Kind | None = None,
    *,
    quantity: str | None = None,
    interval: TargetInterval | None = None,
    width_kind: Kind | None = None,
    arm_ratio: str | None = None,
) -> Support:
    """The support of an estimate built from several estimates.

    Equal records stay as they are. When any input is experimental, the result is
    experimental and joins the reasons and the evidence of every experimental input, in first-seen
    order. Two supported inputs of different rows give an experimental result. With ``kind``,
    every row an input names must also license that kind, and each row that does not adds its
    reason and makes the result experimental. So does a supported input that names no registered
    row, unless it licenses ``quantity`` itself (:attr:`Support.derives`).

    Parameters
    ----------
    supports : iterable of Support
        The support of each input estimate. At least one is required.
    kind : str or None, default None
        A member of :data:`Kind`: the kind the new estimate needs from the rows of its
        inputs. A derived estimate passes ``"derived"``, and a restricted mean of a binned
        survival curve passes ``"restricted_mean"`` or ``"restricted_mean_difference"``.
        ``None`` combines the inputs only.
    quantity : str or None, default None
        What the new estimate is, when the caller knows it: ``"risk ratio"``. ``None`` for an
        arbitrary function of the inputs.
    interval : {"wald", "policy", "percentile", "bca", "point"} or None, default None
        The interval the new estimate shows, ``"point"`` when it shows none. The width of the
        inputs' regressions is read for it (:func:`with_width`). Required with ``kind``.
    width_kind : str or None, default None
        The kind that the width is read for, when it is not ``kind``: a percentile restricted
        mean checks its rows for ``"derived"`` and has a design of its own.
    arm_ratio : str or None, default None
        The ratio of two selected arm means, identified independently of the display name.
        The fitted route checks the direction and interval before granting support.

    Returns
    -------
    Support
        The combined record.

    Raises
    ------
    ValueError
        When ``supports`` is empty.
    TypeError
        When ``kind`` is given and ``interval`` is not.

    Examples
    --------
    >>> from cleverly._support import Support, combine_support
    >>> a = Support("supported", "A study covers it.", ("study-a",), row="R1")
    >>> combine_support([a, a]) == a
    True
    >>> combine_support([a, Support("supported", "Covered.", ("study-b",), row="R2")]).label
    'experimental'
    """
    records = tuple(supports)
    if not records:
        raise ValueError("combine_support needs at least one Support")
    if kind is not None and interval is None:
        raise TypeError("combine_support needs interval= beside a kind")
    return with_width(
        _combined(tuple(without_width(record) for record in records), kind, quantity, arm_ratio),
        joint_ratios(records),
        width_kind or kind or "derived",
        interval or "wald",
    )


def _combined(
    records: tuple[Support, ...], kind: Kind | None, quantity: str | None, arm_ratio: str | None
) -> Support:
    """The combination of :func:`combine_support` over records without a width."""
    combined = _combine(records)
    if kind is None:
        return combined
    rows = {row.id: row for row in registered_rows()}
    reasons: list[str] = []
    clustered = False
    if any(
        record.label == "supported" and record.row not in rows and quantity not in record.derives
        for record in records
    ):
        reasons.append(NO_ROW_DERIVED_REASON)
    target_row = None
    for row_id in _unique(record.row for record in records if record.row is not None):
        row = rows.get(row_id)
        if row is None:
            continue
        if kind == "derived":
            shortfall = row._case_control_shortfall(arm_ratio)
            if shortfall is not None:
                reasons.append(shortfall)
                if all(record.row == row_id for record in records):
                    target_row = row_id
        # A point-only parent has no interval qualification of its own. The cluster condition
        # joins the reason below and not ``reasons``, whose entries change the label.
        clustered = clustered or _cluster_condition(row.key, kind) is not None
        if (
            kind != "point"
            and _outcome_condition(row.key) == UNDECLARED_BOUNDS
            and UNDECLARED_BOUNDS not in combined.reason
        ):
            reasons.append(UNDECLARED_BOUNDS)
        if kind not in row.kinds:
            reasons.append(f"Row {row.id} licenses no {_KIND_NAMES[kind]} for this estimate.")
        else:
            reasons.extend(
                text for shortfall_kind, text in row.shortfalls if shortfall_kind == kind
            )
    if reasons:
        combined = Support(
            "experimental",
            _joined_reasons(
                [*(() if combined.label == "supported" else (combined.reason,)), *reasons],
                records,
            ),
            combined.evidence if combined.label == "experimental" else (),
            row=target_row,
            limits=combined.limits,
        )
    return with_cluster_condition(combined) if clustered else combined


#: How the reason of an unverified point contrast opens (:func:`point_contrast_gap`).
_CONTRAST_GAP: Final = "No registered study checks this point contrast and its {} construction."

#: What replaces that opening for a ratio whose pair a study scored, on a fit whose reference is a
#: third arm.
OTHER_REFERENCE_REASON: Final[str] = (
    "A registered study scored this ratio, but its interval can be checked only when one of the "
    "two arms is the reference of the fit. Set reference= to one of them and fit again."
)


def with_reference_advice(support: Support) -> Support:
    """An unverified ratio's record that says to change the reference arm.

    Parameters
    ----------
    support : Support
        The record :func:`point_contrast_gap` returned for a ratio whose pair a study scored.

    Returns
    -------
    Support
        The record with :data:`OTHER_REFERENCE_REASON` in place of its opening.
    """
    opening = _CONTRAST_GAP.format("interval")
    return replace(support, reason=support.reason.replace(opening, OTHER_REFERENCE_REASON, 1))


def point_contrast_gap(
    combined: Support,
    parents: Sequence[Support],
    *,
    custom: bool = False,
    bootstrap: bool = False,
    point_fit: bool = False,
) -> Support:
    """Keep input restrictions without citing any input study for an unverified result."""
    rows = _unique(item.row for item in parents if item.row is not None)
    if not point_fit and not any(
        row.id in rows and row.key.kind == "point" for row in registered_rows()
    ):
        return combined
    if not custom and not bootstrap and combined.label == "experimental":
        return combined
    interval = "bootstrap interval" if bootstrap else "interval"
    reasons = [
        _CONTRAST_GAP.format(interval),
        "Support for the inputs applies to those estimates only.",
    ]
    if custom:
        reasons.append("A custom function cannot establish a match to a registered target.")
    if rows:
        reasons.append(f"Input rows are {', '.join(rows)}.")
    if combined.label == "experimental":
        reasons.append(combined.reason)
    # Combining point-only inputs can restore an interval condition that none
    # of the individual records states. Keep it even when the claim is declined.
    records = (combined, *parents)
    if any(RATE_CONDITION_SENTENCE in item.reason for item in records) and (
        RATE_CONDITION_SENTENCE not in " ".join(reasons)
    ):
        reasons.append(RATE_CONDITION_SENTENCE)
    return Support(
        "experimental",
        _joined_reasons(reasons, records),
        limits=_unique(item for record in parents for item in record.limits),
    )


def _without_rate_sentence(reason: str) -> str:
    """``reason`` without the rate sentence :func:`support_for` closes a supported interval with."""
    for sentence in _RATE_CONDITIONS:
        reason = reason.removesuffix(f" {sentence}")
    return reason


def _without_interval_sentences(reason: str) -> str:
    """``reason`` without the sentences only an interval carries, which a point reason lacks."""
    bare = _without_rate_sentence(reason)
    for text in _APART_CONDITIONS:
        bare = bare.replace(f" {text}", "")
    return bare


def _combine(records: tuple[Support, ...]) -> Support:
    """The combination of :func:`combine_support` without a kind check."""
    first = records[0]
    if all(record == first for record in records[1:]):
        # The record before the target check belongs to the estimate the check read, and a
        # combined estimate is another one.
        return first if first.row_record is None else replace(first, row_record=None)
    bare = _without_interval_sentences(first.reason)
    if all(
        record.label == "supported"
        and _without_interval_sentences(record.reason) == bare
        and replace(record, reason=first.reason) == first
        for record in records
    ):
        # One record but for its reason: a point-only estimate's reason lacks the interval's
        # rate sentence (RATE_CONDITION_SENTENCE) and cluster condition (CLUSTER_POPULATION),
        # and only a learned rule's own value carries RULE_CONDITIONS.
        def without_rule(record: Support) -> str:
            reason = record.reason
            for text in RULE_CONDITIONS:
                reason = _without_text(reason, text)
            return reason

        longest = max(records, key=lambda record: len(without_rule(record)))
        for text in RULE_CONDITIONS:
            if any(text in record.reason for record in records):
                longest = _with_condition(longest, text)
        return longest
    experimental = [record for record in records if record.label == "experimental"]
    if experimental:
        return Support(
            "experimental",
            _joined_reasons((record.reason for record in experimental), records),
            _unique(item for record in experimental for item in record.evidence),
            limits=_unique(item for record in records for item in record.limits),
        )
    return Support(
        "experimental",
        _joined_reasons([_TWO_ROWS_REASON], records),
        limits=_unique(item for record in records for item in record.limits),
    )


@dataclass(frozen=True)
class Preflight:
    """What the configuration checks of a fit return before any learner runs.

    A group-A rule appends its :class:`~cleverly._refusal.Refusal` to ``conditions`` and the
    checks go on, so a condition never hides a later refusal. A refusal of any other group
    raises as before.

    Parameters
    ----------
    estimands : tuple of str
        The resolved estimand names.
    conditions : tuple of Refusal, default ()
        The group-A conditions the fit meets. Each one makes the fit experimental.
    """

    estimands: tuple[str, ...]
    conditions: tuple[Refusal, ...] = ()


# ----------------------------------------------------------------------- the key

#: The axes of a key, in the order a nearest-row report names them.
KEY_AXES: Final[tuple[str, ...]] = (
    "kind",
    "engine",
    "family",
    "outcome",
    "missing",
    "treatment",
    "weighting",
    "splitting",
    "dependence",
    "qualifiers",
    "options",
)


@dataclass(frozen=True)
class SupportKey:
    """The configuration of a fit, read before any learner runs.

    Every field is hashable, so two keys compare by value. The learner classes are not part
    of the key. A row names them separately, and :class:`Classification` carries them.

    Parameters
    ----------
    kind : {"point", "longitudinal"}
        The estimator family.
    engine : tuple of str
        The estimation procedure: the assessment method and, for C-TMLE, its strategy and design.
        A longitudinal key holds the recursion name.
    family : frozenset of str
        The target families the fit reports, as the ids ``P1`` to ``P14`` of the support
        inventory, ``P12`` being the value of the optimal rule and ``P13`` and ``P14`` the
        CATE and log-CRR projections of a conditional contrast. A row covers a fit when its
        family set holds every family of the fit. A longitudinal key holds the outcome kind,
        the working-model flag and the regimen-kind flags.
    outcome : tuple of str
        The outcome family and whether a continuous outcome declares its bounds.
    missing : tuple of str
        The missing-data structure: ``"complete"`` or the names of what is missing, and
        ``"intermediate"`` for a declared intermediate.
    treatment : tuple of str
        The treatment kind and arm count, or ``vector`` for a vector with a dose. A
        longitudinal key holds the level count of each node, led by ``held`` when one baseline
        treatment is held over every node.
    weighting : {"none", "fixed", "estimated", "two_phase", "case_control"}
        How the observation weights are read.
    splitting : tuple of str
        ``in_sample``, ``stacked``, ``fold_evaluated``, ``fold_targeted``,
        ``fold_targeted_evaluated`` or ``cross_fitted``, followed by ``repeated`` (``repeats`` above
        1), ``copied_splits`` (a repeated refit whose frozen folds hold copies of a split beside
        other splits; no row holds it) and ``supplied_plan`` where they apply.
    dependence : {"iid", "clustered", "t", "below_floor", "replicate", "replicate_below_floor"}
        ``clustered`` from 40 clusters with positive weight mass, ``t`` from the interval floor
        to 39, ``below_floor`` under the floor. The floor is the fit's floor family's
        (:func:`interval_floor`). A fit on a replicate-weight design reads ``replicate`` when
        its smallest design df (:func:`replicate_design_df`) is at least
        :data:`~cleverly._inference_status.REPLICATE_DF_FLOOR`, and ``replicate_below_floor``
        otherwise.
    qualifiers : frozenset of str
        ``strata``, ``known_mechanism``, ``tilted_mechanism`` (a declaration read in the
        weighted sample, ``mechanism_law="sample"``, which the fit estimates as a tilt) and, on a
        learned-rule fit with clusters of unequal
        sizes, ``unequal_clusters``. A ``TMLE`` fit with
        ``calibrate_propensity=False`` adds ``raw_propensity_variance`` (X151-F18). A
        learned-rule fit with a rule learner adds
        ``rule_learner_blip``, ``rule_learner_weighted_classification`` or
        ``rule_learner_ep``, and one with a comparator beside the rule (a known regime of
        ``interventions=`` or a :class:`~cleverly.interventions.NaturalCourse`) adds
        ``known_regimes``. Beside it, ``known_stochastic_regimes`` unless every known regime is
        a ``Static`` level or a known ``Rule`` (:func:`stochastic_comparators`), and
        ``natural_course`` when a natural course is declared. A longitudinal key holds
        ``known_treatment@t`` or ``known_censoring@t`` for each factor the data declare known,
        by role and 1-based node ``t`` and never by column name, and ``tilted_mechanism`` when
        a declared node is read in the weighted sample. The key of a drift-corrected survival
        fit that declares some censoring factors and not all also holds
        ``estimated_censoring@t`` for each node whose censoring it estimates. A clustered key on
        the ``t`` tier adds ``adaptive_nuisance`` when a nuisance learner the fit uses is
        data-adaptive (:func:`adaptive_nuisance`). An in-sample key adds
        ``in_sample_adaptive`` when a nuisance learner the fit uses is outside the Donsker
        classes (:func:`donsker`; :data:`IN_SAMPLE_ADAPTIVE`). A row that does not declare
        either still covers the fit (:data:`SOFT_QUALIFIERS`).
    options : tuple of tuple
        ``(name, value)`` pairs of the options that change the estimator's arithmetic, sorted
        on a point key and in a fixed order on a longitudinal key, which the registered rows'
        keys share. A key holds ``submodel_alpha`` when the fit declares a number for the logistic
        outcome bound in place of ``"auto"``. A point key holds the ``stopping`` rule, whether the
        fit declares ``outcome_by_arm=True``, the ``conditional_form`` of the ATT and ATC, a
        ``patience`` or a ``treatment_adjustment`` subset, and under a declared stopping rule the
        ``step_bound`` (``"none"``, ``"search"`` or ``"fixed"``) and the reported ``iterate``; under
        ``stopping="relative"`` those two read ``"none"`` and ``"last"``, because the walk then
        stops only at a solved score equation. A point key on the policy axis holds the policy
        density ``ratio``, ``tuned_cap`` when a policy has a cap tuned on the data, and
        ``fitted_policy`` when a policy is fitted on each fold. A two-phase point key holds the
        ``sampling`` route, and ``user_weights`` when its user weights vary over the phase-two rows.
        A case-control key holds how the ``prevalence`` is given. A longitudinal key holds the
        inverse-probability ``normalization``, the policy density ``ratio``, the ``survival_model``,
        the hazard ``targeting`` algorithm, the ``isotonic`` projection, whether the fit declares
        ``node_bounds``, the ``hazard_pooling``, whether it declares a ``ratio_trim``, whether the
        data declare a ``markov_order``, whether a regimen has a ``tuned_cap`` or a
        ``fitted_policy``, the ``stopping``, ``step_bound`` and ``iterate`` of a point key, and
        ``later_covariates``: whether a hazard fit (``survival_model="hazard"``) has a covariate
        block at a node after the first, and, last and on a joint fit only, ``("joint_learner",
        "deep_ltmle")`` for the Deep LTMLE joint construction, followed under
        ``joint_initial="stack"`` by ``("joint_initial", "stack")``. No key holds the band's
        ``multiplier_kind`` or ``band_scale``: pointwise inference never reads them, so they are
        checked against the row's ``band_options`` by :func:`band_support` alone. A key of a fit
        with an incremental odds tilt holds its ``tilt_ratio``
        (:func:`~cleverly.interventions.incremental.tilt_ratio`, the largest over the fit's tilts),
        and a longitudinal key with a ``RiskRatioTilt`` node holds ``rr_delta``, the smallest and
        largest delta. A row holds the largest ratio and the delta range its study measured. A
        cross-fitted key holds the realized fold count of its splits (:func:`split_options`):
        ``single_split_folds`` on one split with pooled targeting, ``evaluation_folds`` on one split
        whose folds also target or evaluate the estimate, and ``outer_folds`` with ``repeats`` (or
        ``mean_repeats``) on a repeated fit. The options of :data:`RANGE_OPTIONS` compare as ranges
        (:func:`option_covered`), every other option by equality.
    """

    kind: str
    engine: tuple[str, ...]
    family: frozenset[str]
    outcome: tuple[str, ...]
    missing: tuple[str, ...]
    treatment: tuple[str, ...]
    weighting: str
    splitting: tuple[str, ...]
    dependence: str
    qualifiers: frozenset[str]
    options: tuple[tuple[str, Any], ...]

    def axes(self) -> dict[str, Any]:
        """The value of each axis, by name, in :data:`KEY_AXES` order.

        Returns
        -------
        dict of str to Any
            The axis values. A frozenset appears as a sorted tuple, so the mapping is stable.
        """
        values: dict[str, Any] = {}
        for name in KEY_AXES:
            value = getattr(self, name)
            values[name] = tuple(sorted(value)) if isinstance(value, frozenset) else value
        return values

    def is_covered_by(self, row_key: SupportKey) -> bool:
        """Whether ``row_key`` covers this key.

        Every axis must be equal, except the family axis, where the row covers the fit when the
        row's families include every family of the fit, and the qualifier axis, where a soft
        qualifier (:data:`SOFT_QUALIFIERS`) the row does not declare is ignored.

        Parameters
        ----------
        row_key : SupportKey
            The key of a support row.

        Returns
        -------
        bool
            ``True`` when the fit falls inside the row.
        """
        return not self.differing_axes(row_key)

    def differing_axes(self, other: SupportKey) -> tuple[str, ...]:
        """The names of the axes on which this key is not covered by ``other``.

        The family axis differs when this key holds a family that ``other`` lacks. The options
        axis differs when :func:`options_covered` is false. When the splitting differs, the
        options that describe the splits (:data:`_SPLIT_OPTIONS`) follow from it and are not
        compared. Every other axis differs when the values are unequal.

        Parameters
        ----------
        other : SupportKey
            The key of a support row.

        Returns
        -------
        tuple of str
            The axis names, in :data:`KEY_AXES` order.
        """
        mine, theirs = self.axes(), other.axes()
        differing = []
        for name in KEY_AXES:
            if name == "family":
                if not self.family <= other.family:
                    differing.append(name)
            elif name == "qualifiers":
                # A soft qualifier the row does not declare is not a difference.
                soft = SOFT_QUALIFIERS - other.qualifiers
                if self.qualifiers - soft != other.qualifiers:
                    differing.append(name)
            elif name == "options":
                options = self.options, other.options
                if self.splitting != other.splitting:
                    options = tuple(  # type: ignore[assignment]
                        tuple(pair for pair in pairs if pair[0] not in _SPLIT_OPTIONS)
                        for pairs in options
                    )
                if not options_covered(*options):
                    differing.append(name)
            elif mine[name] != theirs[name]:
                differing.append(name)
        return tuple(differing)

    def to_json(self) -> dict[str, Any]:
        """The key as a JSON-ready mapping.

        Returns
        -------
        dict of str to Any
            Each axis as a string, a list, or a list of pairs.
        """
        return json.loads(json.dumps(self.axes(), default=_jsonable))


def _jsonable(value: Any) -> Any:
    """Serialise a value a key can hold that the json module does not."""
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return repr(value)


def floor_family(key: SupportKey) -> str | None:
    """The floor family of the fit ``key`` describes, or ``None`` for an unmeasured one.

    It reads the axes the estimators' own floor hooks read: the engine, the splitting scheme,
    the ``known_mechanism`` qualifier and DR-TMLE's ``reduced_crossfit`` option.

    Parameters
    ----------
    key : SupportKey
        The fit's key.

    Returns
    -------
    str or None
        A key of :data:`~cleverly._inference_status.CLUSTER_INTERVAL_FLOORS`, or ``None``.
    """
    scheme = key.splitting[0] if key.splitting else ""
    repeated = "repeated" in key.splitting
    if key.kind == "point":
        return point_floor_family(
            key.engine[0] if key.engine else "",
            scheme,
            repeated=repeated,
            known_mechanism="known_mechanism" in key.qualifiers,
            foldwise=dict(key.options).get("reduced_crossfit") == "foldwise",
            truncation_measured=UNMEASURED_TRUNCATION not in key.qualifiers,
        )
    return longitudinal_floor_family(
        key.engine[0] if key.engine else "",
        cross_fitted=scheme == "cross_fitted",
        repeated=repeated,
    )


def interval_floor(key: SupportKey) -> int:
    """The cluster count below which ``key`` reads ``below_floor``: its floor family's floor.

    Parameters
    ----------
    key : SupportKey
        The fit's key.

    Returns
    -------
    int
        The interval floor of the fit's family (:func:`floor_family`), or the default floor of
        its kind.
    """
    return cluster_interval_floor(floor_family(key), longitudinal=key.kind != "point")


def _dependence(clusters: int | None, floor: int) -> str:
    """The dependence tier of a fit that reads ``clusters`` effective clusters, rounded."""
    if clusters is None:
        return "iid"
    if clusters >= FEW_CLUSTER_THRESHOLD:
        return "clustered"
    if clusters >= floor:
        return "t"
    return "below_floor"


def _with_dependence(key: SupportKey, data: Any) -> SupportKey:
    """``key`` with its dependence tier, read against the floor of its floor family.

    A fit on the ``clustered`` or ``t`` tier also holds the option :data:`CLUSTER_SIZE`, its
    cluster imbalance (:func:`_cluster_imbalance`), which a clustered row covers only up to the
    imbalance its cells drew (X182-F13), and the option :data:`CLUSTER_COUNT`, its fewest
    positive-mass clusters (:func:`_cluster_count`), which a clustered row covers only down to
    the fewest clusters its cells drew (X182-F14).

    A replicate fit reads ``"replicate"`` when the smallest design df over the whole design and
    each declared baseline stratum is at least
    :data:`~cleverly._inference_status.REPLICATE_DF_FLOOR`, and ``"replicate_below_floor"``
    otherwise. Those are the rows the point estimates read before the fit; an estimate on a
    smaller df of its own reads below the floor at :func:`support_for`
    (:func:`replicate_below_floor`, X2).
    """
    if getattr(data, "replicates", None) is not None:
        tier = (
            "replicate"
            if replicate_design_df(data) >= REPLICATE_DF_FLOOR
            else "replicate_below_floor"
        )
        return replace(key, dependence=tier)
    key = replace(key, dependence=_dependence(_effective_cluster_count(data), interval_floor(key)))
    if key.dependence in ("clustered", "t"):
        imbalance = _cluster_imbalance(data)
        if imbalance is not None:
            # X182-F13: a clustered row covers only clusters no more unequal than its cells drew.
            options = {**dict(key.options), CLUSTER_SIZE: imbalance}
            key = replace(key, options=tuple(sorted(options.items())))
        count = _cluster_count(data)
        if count is not None:
            # X182-F14: and only fits with at least as many clusters as its cells drew.
            options = {**dict(key.options), CLUSTER_COUNT: count}
            key = replace(key, options=tuple(sorted(options.items())))
    return key


def replicate_below_floor(key: SupportKey, reference_df: float | None) -> bool:
    """Whether one estimate of a replicate fit reads below :data:`REPLICATE_DF_FLOOR`.

    The fit's key reads the design and each declared baseline stratum before the fit. An
    estimate whose curve is zero on whole PSUs outside any declared stratum, such as an
    indicator projection over a few PSUs, has a smaller design df of its own, and its
    ``reference_df`` reads it (X2, plan 3.4).

    Parameters
    ----------
    key : SupportKey
        The fit's key.
    reference_df : float or None
        The estimate's t-reference df, or ``None`` when it shows no interval.

    Returns
    -------
    bool
        ``True`` when the key reads ``"replicate_below_floor"``, or reads ``"replicate"`` and
        the estimate's own df is below the floor.
    """
    if key.dependence == "replicate_below_floor":
        return True
    return (
        key.dependence == "replicate"
        and reference_df is not None
        and reference_df < REPLICATE_DF_FLOOR
    )


def replicate_design_df(data: Any) -> float:
    """The smallest design df of a replicate fit: over the design and each baseline stratum.

    Parameters
    ----------
    data : CausalData
        Data with ``replicates``.

    Returns
    -------
    float
        The smallest :func:`~cleverly.inference.replicate.estimate_df`.
    """
    from .inference.replicate import estimate_df

    rw = data.replicates
    values = [estimate_df(rw)]
    strata = getattr(data, "strata", None)
    if strata is not None:
        values.extend(estimate_df(rw, (strata == code).astype(float)) for code in np.unique(strata))
    return float(min(values))


#: The replicate types whose designs are stratified, so folds drawn without ``strata=`` do not
#: meet Karim's (C2) balance.
_STRATIFIED_REPLICATE_TYPES: Final = frozenset({"BRR", "Fay", "JKn", "bootstrap"})


def unbalanced_psu_folds(estimator: Any, data: Any) -> bool:
    """Whether a cross-fitted replicate fit's folds miss Karim's (C2) balance within strata.

    Two cases: no design ``strata=`` on a stratified type, or a declared split plan with
    more folds than the smallest stratum's PSU groups, or with a stratum whose groups some
    repeat of the plan does not spread evenly over the folds. A generated split under
    ``strata=`` is drawn balanced (:func:`~cleverly.learners.crossfit.psu_balanced_folds`) and
    takes no qualifier.

    Parameters
    ----------
    estimator : TMLE or LTMLE or SDR or IPSI
        The estimator; a longitudinal one cross-fits when ``n_folds > 1``.
    data : CausalData or LongitudinalData
        The prepared data.

    Returns
    -------
    bool
        ``True`` in either case.
    """
    rw = getattr(data, "replicates", None)
    # A longitudinal estimator cross-fits when it draws more than one fold.
    cross_fit = getattr(estimator, "cross_fit", None)
    if cross_fit is None:
        cross_fit = int(getattr(estimator, "n_folds", 1)) > 1
    if rw is None or not cross_fit:
        return False
    if rw.strata is None:
        return rw.type in _STRATIFIED_REPLICATE_TYPES
    plan = getattr(estimator, "split_plan", None)
    if plan is None:
        return False
    groups = np.asarray(data.cluster)
    live = np.asarray(rw.positive)
    folds = int(plan.n_folds)
    for h in np.unique(rw.strata):
        members = np.unique(groups[live & (rw.strata == h)])
        if members.size < folds:
            return True
        rows = np.array([np.flatnonzero(groups == g)[0] for g in members])
        for drawn in plan.assignments:
            counts = np.bincount(np.asarray(drawn)[rows], minlength=folds)
            if int(counts.max() - counts.min()) > 1:
                return True
    return False


def _effective_cluster_count(data: Any) -> int | None:
    """``floor(K + 0.5)`` of the fewest effective clusters one estimate reads, ``None`` unclustered.

    The design-only count the fit's status reads
    (:func:`~cleverly.inference.cluster.effective_clusters`): the conservative reading over the
    baseline strata, with the treatment arms of a point fit with an arm-coded treatment.
    """
    cluster = getattr(data, "cluster", None)
    if cluster is None:
        return None
    from .data.causal_data import CausalData
    from .inference.cluster import effective_clusters

    arms = None
    if isinstance(data, CausalData):
        from .estimators.base import treatment_arms

        arms = treatment_arms(data) or None
    weights = data.weights if getattr(data, "is_weighted", True) else None
    return effective_clusters(
        cluster, weights=weights, strata=getattr(data, "strata", None), arms=arms
    ).rounded


#: The option of a clustered fit's key that holds its cluster imbalance ``(by_rows, by_weight)``
#: (:func:`_cluster_imbalance`). A row holds the largest imbalance its licensing cells drew
#: (``CLUSTER_LIMITS`` of :mod:`cleverly._support_rows`), and covers a fit only up to it.
CLUSTER_SIZE: Final[str] = "cluster_size"


def cluster_imbalance(cluster: Any, weights: Any = None, strata: Any = None) -> tuple[float, float]:
    """The largest cluster over the mean cluster, by rows and by weight mass, unrounded.

    Over the clusters with positive weight mass: ``by_rows`` is the most rows with positive
    weight in one cluster over the mean such count, and ``by_weight`` is the largest cluster
    weight mass over the mean mass. Each maximum is taken on its own. With baseline strata,
    each number is the largest over the whole fit and each stratum, since each stratum's
    estimate has its own sandwich (as :func:`~cleverly.inference.cluster.fewest_clusters`
    counts clusters).

    Parameters
    ----------
    cluster : array-like
        The cluster label of each row.
    weights : array-like or None, default None
        The observation weight of each row; ``None`` weighs every row 1.
    strata : array-like or None, default None
        The baseline stratum code of each row.

    Returns
    -------
    tuple of float
        ``(by_rows, by_weight)``, both 1.0 for equal, equally weighted clusters.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly._support import cluster_imbalance
    >>> cluster_imbalance(np.repeat(np.arange(4), [2, 2, 2, 6]))
    (2.0, 2.0)
    """
    import numpy as np

    labels = np.asarray(cluster).reshape(-1)
    w = (
        np.ones(labels.size, dtype=float)
        if weights is None
        else np.asarray(weights, dtype=float).reshape(-1)
    )

    def one(mask: Any) -> tuple[float, float]:
        positive = mask & (w > 0.0)
        if not positive.any():
            return 1.0, 1.0
        _, codes = np.unique(labels[positive], return_inverse=True)
        rows = np.bincount(codes).astype(float)
        mass = np.bincount(codes, weights=w[positive])
        return float(rows.max() / rows.mean()), float(mass.max() / mass.mean())

    parts = [one(np.ones(labels.size, dtype=bool))]
    if strata is not None:
        levels = np.asarray(strata).reshape(-1)
        parts.extend(one(levels == level) for level in np.unique(levels))
    return max(p[0] for p in parts), max(p[1] for p in parts)


def _half_up(value: float) -> float:
    """``value`` rounded half up to two decimals, as a fit's imbalance reads."""
    from decimal import ROUND_HALF_UP, Decimal

    return float(Decimal(repr(float(value))).quantize(Decimal("0.01"), ROUND_HALF_UP))


def measured_imbalance(value: float) -> float:
    """A measured imbalance rounded up to two decimals, as a row declares it.

    Examples
    --------
    >>> from cleverly._support import measured_imbalance
    >>> measured_imbalance(2.0833), measured_imbalance(1.0)
    (2.09, 1.0)
    """
    return math.ceil(float(value) * 100 - 1e-9) / 100


def _cluster_imbalance(data: Any) -> tuple[float, float] | None:
    """A clustered fit's :func:`cluster_imbalance`, each number rounded half up to two decimals.

    ``None`` for data without a cluster column or with a replicate-weight design, which reads
    its own tier. The rounding keeps an equal-size fit with a row dropped in cleaning on its
    equal-size row from about 200 rows (18 / 17.99 reads 1.00).
    """
    cluster = getattr(data, "cluster", None)
    if cluster is None or getattr(data, "replicates", None) is not None:
        return None
    weights = data.weights if getattr(data, "is_weighted", False) else None
    return fit_imbalance(cluster, weights=weights, strata=getattr(data, "strata", None))


#: The option of a clustered fit's key that holds its fewest positive-mass clusters
#: (:func:`_cluster_count`). A row holds the fewest clusters its licensing cells drew
#: (``CLUSTER_COUNTS`` of :mod:`cleverly._support_rows`), and covers a fit only down to it.
CLUSTER_COUNT: Final[str] = "cluster_count"


def _cluster_count(data: Any) -> int | None:
    """A clustered fit's fewest positive-mass clusters, over the fit and each baseline stratum.

    :func:`~cleverly.inference.cluster.fewest_clusters` of the rows :func:`_cluster_imbalance`
    reads, the raw count rather than the effective count the dependence tier reads, so a row's
    declared count is the number of clusters its cells drew. ``None`` where
    :func:`_cluster_imbalance` is ``None``.
    """
    cluster = getattr(data, "cluster", None)
    if cluster is None or getattr(data, "replicates", None) is not None:
        return None
    from .inference.cluster import fewest_clusters

    weights = data.weights if getattr(data, "is_weighted", False) else None
    return fewest_clusters(
        np.asarray(cluster), strata=getattr(data, "strata", None), weights=weights
    )


def fit_imbalance(cluster: Any, weights: Any = None, strata: Any = None) -> tuple[float, float]:
    """A fit's :func:`cluster_imbalance`, each number rounded half up to two decimals.

    Parameters
    ----------
    cluster : array-like
        The cluster label of each row.
    weights : array-like or None, default None
        The observation weight of each row.
    strata : array-like or None, default None
        The baseline stratum code of each row.

    Returns
    -------
    tuple of float
        ``(by_rows, by_weight)`` as a fit's key holds them.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly._support import fit_imbalance
    >>> fit_imbalance(np.repeat(np.arange(20), [17] + [18] * 19))
    (1.0, 1.0)
    """
    by_rows, by_weight = cluster_imbalance(cluster, weights=weights, strata=strata)
    return _half_up(by_rows), _half_up(by_weight)


def _weighting(data: Any) -> str:
    """``"estimated"``, ``"fixed"`` or ``"none"``, as the data declares its weights.

    A sampling design reads its own value, ``"two_phase"`` or ``"case_control"``.
    """
    if getattr(data, "two_phase", None) is not None:
        return "two_phase"
    if getattr(data, "case_control", None) is not None:
        return "case_control"
    if not data.is_weighted:
        return "none"
    return "estimated" if data.weight_spec.estimated else "fixed"


#: The fold options of a cross-fitted key (:func:`split_options`, X310). Each holds the realized
#: count, not the one requested. ``single_split_folds`` is one split with pooled targeting: each
#: nuisance trains on ``n (K - 1) / K`` rows, so a row covers at least its count, on the
#: conditions that ``docs/technical-reference/cv-tmle.md`` states (learners that do not get
#: worse with more rows and, near ``K = n``, that one row barely moves). ``evaluation_folds`` is
#: one split whose folds
#: also target or evaluate the estimate: those steps read ``n / K`` rows, which shrink as ``K``
#: grows, so no range transfers and a row covers its count alone. ``outer_folds`` is the
#: count of a repeated fit's splits, exact, beside the number of splits its median
#: (``repeats``) or its mean (``mean_repeats``, a learned-rule value) combines.
SINGLE_SPLIT_FOLDS: Final[str] = "single_split_folds"
EVALUATION_FOLDS: Final[str] = "evaluation_folds"
OUTER_FOLDS: Final[str] = "outer_folds"
REPEATS: Final[str] = "repeats"
MEAN_REPEATS: Final[str] = "mean_repeats"

#: Two more options of a repeated structural key (:func:`structural_key`, X165-F10b): where its
#: splits come from, and the unit count.
SPLIT_SOURCE: Final[str] = "split_source"
UNITS: Final[str] = "units"

#: Options a row holds as the measured range rather than one value (X157-F3, F10, X165-F10b,
#: X310).
RANGE_OPTIONS: Final[frozenset[str]] = frozenset(
    {
        "tilt_ratio",
        "rr_delta",
        "cluster_size",
        "cluster_count",
        SINGLE_SPLIT_FOLDS,
        REPEATS,
        MEAN_REPEATS,
        UNITS,
    }
)

#: The options that describe a fit's splits, which only keys of one ``splitting`` share.
_SPLIT_OPTIONS: Final[frozenset[str]] = frozenset(
    {
        SINGLE_SPLIT_FOLDS,
        EVALUATION_FOLDS,
        SPLIT_SOURCE,
        OUTER_FOLDS,
        REPEATS,
        MEAN_REPEATS,
        UNITS,
    }
)

#: Range options a row may hold that a fit without them still reaches: a regimen row's measured
#: tilt range binds no fit without a tilt. ``cluster_size`` and ``cluster_count`` are not among
#: them: a clustered row covers no fit key that lacks either, and a fit that holds either matches
#: no row that lacks it. Nor are the fold options: a cross-fitted fit matches no row that lacks
#: them.
_ROW_ONLY_RANGE_OPTIONS: Final[frozenset[str]] = frozenset({"tilt_ratio", "rr_delta"})

#: The relative slack of a range comparison, so that a ratio computed as 2.0000000001 from the
#: factors 0.5 and 1 still reads the row measured at 2.
_RANGE_SLACK: Final[float] = 1e-9


def option_covered(name: str, fit: Any, row: Any) -> bool:
    """Whether a fit's value of option ``name`` lies inside a row's.

    Parameters
    ----------
    name : str
        The option name.
    fit : object
        The fit key's value.
    row : object
        The row key's value.

    Returns
    -------
    bool
        For ``tilt_ratio``, whether the fit's ratio is at most the row's measured largest. For
        ``rr_delta``, whether the fit's ``(smallest, largest)`` delta lies in the row's range.
        For ``cluster_size``, whether each of the fit's ``(by_rows, by_weight)`` imbalances is at
        most the row's. For ``cluster_count``, whether the fit has at least the row's fewest
        clusters. For ``single_split_folds``, whether the fit's split has at least the row's
        fewest folds. For ``repeats``, whether the fit combines at least the row's fewest splits
        and an odd number of them, so that one split is the central one of the median. For
        ``mean_repeats``, whether the fit averages at least the row's fewest splits. For
        ``units``, whether the fit has at least the row's fewest units. For every other option,
        ``evaluation_folds`` and ``outer_folds`` among them, whether the two values are equal.

    Examples
    --------
    >>> from cleverly._support import option_covered
    >>> option_covered("tilt_ratio", 1.5, 2.0), option_covered("tilt_ratio", 3.0, 2.0)
    (True, False)
    >>> option_covered("rr_delta", (0.25, 2.0), (0.25, 1.0))
    False
    >>> option_covered("cluster_size", (1.0, 1.0), (2.09, 2.09))
    True
    >>> option_covered("cluster_size", (1.0, 2.1), (2.09, 2.09))
    False
    >>> option_covered("cluster_count", 200, 200), option_covered("cluster_count", 199, 200)
    (True, False)
    >>> [option_covered("single_split_folds", folds, 5) for folds in (2, 4, 5, 10)]
    [False, False, True, True]
    >>> [option_covered("evaluation_folds", folds, 5) for folds in (2, 5, 10)]
    [False, True, False]
    >>> [option_covered("repeats", count, 11) for count in (9, 11, 12, 13)]
    [False, True, False, True]
    >>> [option_covered("mean_repeats", count, 5) for count in (3, 5, 6)]
    [False, True, True]
    >>> option_covered("units", 500, 500), option_covered("units", 499, 500)
    (True, False)
    """
    if name in (CLUSTER_COUNT, UNITS, SINGLE_SPLIT_FOLDS, MEAN_REPEATS):
        return int(fit) >= int(row)
    if name == REPEATS:
        return int(fit) >= int(row) and int(fit) % 2 == 1
    if name == CLUSTER_SIZE:
        return all(
            float(mine) <= float(theirs) * (1.0 + _RANGE_SLACK)
            for mine, theirs in zip(fit, row, strict=True)
        )
    if name == "tilt_ratio":
        return float(fit) <= float(row) * (1.0 + _RANGE_SLACK)
    if name == "rr_delta":
        low, high = fit
        row_low, row_high = row
        return float(row_low) * (1.0 - _RANGE_SLACK) <= float(low) and float(high) <= float(
            row_high
        ) * (1.0 + _RANGE_SLACK)
    return bool(fit == row)


def options_covered(fit: tuple[tuple[str, Any], ...], row: tuple[tuple[str, Any], ...]) -> bool:
    """Whether a fit key's options lie inside a row key's: the same names, each covered.

    Parameters
    ----------
    fit : tuple of tuple
        The fit key's ``(name, value)`` pairs.
    row : tuple of tuple
        The row key's pairs.

    Returns
    -------
    bool
        ``True`` when both hold the same option names, apart from a ``tilt_ratio`` or
        ``rr_delta`` range that only the row holds, and :func:`option_covered` holds for
        each. A row of several regimen kinds holds the measured tilt range, which a fit with
        no tilt does not reach.
    """
    if not any(name in RANGE_OPTIONS for name, _ in fit) and not any(
        name in RANGE_OPTIONS for name, _ in row
    ):
        return fit == row
    mine, theirs = dict(fit), dict(row)
    row_names = {name for name in theirs if name not in _ROW_ONLY_RANGE_OPTIONS or name in mine}
    return mine.keys() == row_names and all(
        option_covered(name, value, theirs[name]) for name, value in mine.items()
    )


def split_options(
    folds: int | tuple[int, ...],
    *,
    repeats: int = 1,
    fold_evaluated: bool = False,
    mean_combined: bool = False,
) -> dict[str, Any]:
    """The fold options of a key, from the splits the fit realized.

    Parameters
    ----------
    folds : int or tuple of int
        The realized folds of each split. ``1`` is an in-sample fit, whose key holds none of
        these options. A repeated fit on frozen splits of different fold counts gives the
        distinct counts, which equal no row's ``outer_folds``.
    repeats : int, default 1
        How many splits the reported estimate combines.
    fold_evaluated : bool, default False
        Whether the folds also target or evaluate the estimate (every point scheme but
        ``"stacked"``).
    mean_combined : bool, default False
        Whether a repeated fit reports the mean over its splits, as a learned-rule value does,
        rather than their median.

    Returns
    -------
    dict
        The option names and values.

    Examples
    --------
    >>> from cleverly._support import split_options
    >>> split_options(1), split_options(5), split_options(5, fold_evaluated=True)
    ({}, {'single_split_folds': 5}, {'evaluation_folds': 5})
    >>> split_options(5, repeats=3)
    {'outer_folds': 5, 'repeats': 3}
    """
    held = tuple(int(count) for count in folds) if isinstance(folds, tuple) else int(folds)
    if held == 1:
        return {}
    if repeats > 1:
        return {OUTER_FOLDS: held, MEAN_REPEATS if mean_combined else REPEATS: int(repeats)}
    return {EVALUATION_FOLDS if fold_evaluated else SINGLE_SPLIT_FOLDS: held}


def range_reason(key: SupportKey, row_key: SupportKey) -> str | None:
    """The sentence that names a fit's tilt beside the range the nearest row measured.

    Parameters
    ----------
    key : SupportKey
        The fit's key.
    row_key : SupportKey
        The nearest row's key.

    Returns
    -------
    str or None
        One sentence for each of ``tilt_ratio``, ``rr_delta``, ``cluster_size``,
        ``cluster_count``, ``units``, ``single_split_folds``, ``evaluation_folds``,
        ``repeats``, ``mean_repeats``, ``outer_folds`` and ``split_source`` that both keys hold
        and whose fit value is outside the row's, or ``None`` when there is none.

    Examples
    --------
    >>> from cleverly._support import SupportKey, range_reason
    >>> def key(**options):
    ...     return SupportKey(kind="longitudinal", engine=("snmm",), family=frozenset(),
    ...                       outcome="binary", missing=("complete",), treatment=("binary",),
    ...                       weighting="none", splitting=("cross_fitted", "repeated"),
    ...                       dependence="iid", qualifiers=frozenset(),
    ...                       options=tuple(options.items()))
    >>> row = key(split_source="drawn", outer_folds=2, repeats=11, units=500)
    >>> reason = range_reason(key(split_source="drawn", outer_folds=2, repeats=12, units=499), row)
    >>> print(reason)  # doctest: +NORMALIZE_WHITESPACE
    The fit has 499 units; the nearest row's study measured no fewer than 500. The fit combines
    12 splits, an even count; the nearest row's study measured odd counts (one central split) only.
    >>> reason = range_reason(key(split_source="frozen", outer_folds=3, repeats=11, units=500), row)
    >>> print(reason)  # doctest: +NORMALIZE_WHITESPACE
    The fit's splits have 3 folds; the nearest row's study measured repeated fits of 2 folds
    only. The fit's splits were supplied as frozen folds; the rows cover splits the fit draws.
    >>> print(range_reason(key(single_split_folds=2), key(single_split_folds=5)))
    The fit's split has 2 folds; the nearest row's study measured no fewer than 5.
    """
    mine, theirs = dict(key.options), dict(row_key.options)
    sentences = []
    if (
        "tilt_ratio" in mine
        and "tilt_ratio" in theirs
        and not option_covered("tilt_ratio", mine["tilt_ratio"], theirs["tilt_ratio"])
    ):
        reached, measured = distinct_texts(mine["tilt_ratio"], theirs["tilt_ratio"], spec="g")
        sentences.append(
            f"The fit's odds tilts reach a factor ratio of {reached} "
            f"(largest level factor over smallest); the nearest row's study measured "
            f"ratios up to {measured}."
        )
    if (
        "rr_delta" in mine
        and "rr_delta" in theirs
        and not option_covered("rr_delta", mine["rr_delta"], theirs["rr_delta"])
    ):
        low, high, row_low, row_high = distinct_texts(
            *mine["rr_delta"], *theirs["rr_delta"], spec="g"
        )
        sentences.append(
            f"The fit's RiskRatioTilt deltas run from {low} to {high}; "
            f"the nearest row's study measured deltas from {row_low} to {row_high}."
        )
    if (
        CLUSTER_SIZE in mine
        and CLUSTER_SIZE in theirs
        and not option_covered(CLUSTER_SIZE, mine[CLUSTER_SIZE], theirs[CLUSTER_SIZE])
    ):
        by_rows, by_weight = mine[CLUSTER_SIZE]
        row_rows, row_weight = theirs[CLUSTER_SIZE]
        size, row_size = distinct_texts(by_rows, row_rows, spec=".2f")
        mass, row_mass = distinct_texts(by_weight, row_weight, spec=".2f")
        sentences.append(
            f"The fit's largest cluster is {size} times the mean cluster size "
            f"({mass} times the mean cluster weight); the nearest row's study "
            f"measured clusters up to {row_size} times the mean "
            f"({row_mass} by weight)."
        )
    if (
        CLUSTER_COUNT in mine
        and CLUSTER_COUNT in theirs
        and not option_covered(CLUSTER_COUNT, mine[CLUSTER_COUNT], theirs[CLUSTER_COUNT])
    ):
        sentences.append(
            f"The fit has {int(mine[CLUSTER_COUNT])} clusters; the nearest row's study measured "
            f"no fewer than {int(theirs[CLUSTER_COUNT])}."
        )
    sentences.extend(_split_sentences(mine, theirs))
    return " ".join(sentences) or None


def _split_sentences(mine: Mapping[str, Any], theirs: Mapping[str, Any]) -> list[str]:
    """The :func:`range_reason` sentences of the options that describe a fit's splits."""
    sentences = []
    if UNITS in mine and UNITS in theirs and not option_covered(UNITS, mine[UNITS], theirs[UNITS]):
        sentences.append(
            f"The fit has {int(mine[UNITS])} units; the nearest row's study measured no fewer "
            f"than {int(theirs[UNITS])}."
        )
    if (
        SINGLE_SPLIT_FOLDS in mine
        and SINGLE_SPLIT_FOLDS in theirs
        and not option_covered(
            SINGLE_SPLIT_FOLDS, mine[SINGLE_SPLIT_FOLDS], theirs[SINGLE_SPLIT_FOLDS]
        )
    ):
        sentences.append(
            f"The fit's split has {int(mine[SINGLE_SPLIT_FOLDS])} folds; the nearest row's study "
            f"measured no fewer than {int(theirs[SINGLE_SPLIT_FOLDS])}."
        )
    if (
        EVALUATION_FOLDS in mine
        and EVALUATION_FOLDS in theirs
        and mine[EVALUATION_FOLDS] != theirs[EVALUATION_FOLDS]
    ):
        sentences.append(
            f"The fit targets or evaluates its estimate in {int(mine[EVALUATION_FOLDS])} folds; "
            f"the nearest row's study measured {int(theirs[EVALUATION_FOLDS])} folds only."
        )
    if (
        MEAN_REPEATS in mine
        and MEAN_REPEATS in theirs
        and not option_covered(MEAN_REPEATS, mine[MEAN_REPEATS], theirs[MEAN_REPEATS])
    ):
        sentences.append(
            f"The fit averages {int(mine[MEAN_REPEATS])} splits; the nearest row's study measured "
            f"no fewer than {int(theirs[MEAN_REPEATS])}."
        )
    if REPEATS in mine and REPEATS in theirs:
        count, floor = int(mine[REPEATS]), int(theirs[REPEATS])
        if count < floor:
            sentences.append(
                f"The fit combines {count} splits; the nearest row's study measured no fewer "
                f"than {floor}."
            )
        elif count % 2 == 0:
            sentences.append(
                f"The fit combines {count} splits, an even count; the nearest row's study "
                "measured odd counts (one central split) only."
            )
    if OUTER_FOLDS in mine and OUTER_FOLDS in theirs and mine[OUTER_FOLDS] != theirs[OUTER_FOLDS]:
        held = mine[OUTER_FOLDS]
        counts = " and ".join(map(str, held if isinstance(held, tuple) else (held,)))
        sentences.append(
            f"The fit's splits have {counts} folds; the nearest row's study "
            f"measured repeated fits of {int(theirs[OUTER_FOLDS])} folds only."
        )
    if (
        mine.get(SPLIT_SOURCE) == "frozen"
        and SPLIT_SOURCE in theirs
        and theirs[SPLIT_SOURCE] != "frozen"
    ):
        sentences.append(
            "The fit's splits were supplied as frozen folds; the rows cover splits the fit draws."
        )
    return sentences


def _option(value: Any) -> Any:
    """A hashable stand-in for an option value."""
    if isinstance(value, (bool, int, float, str, type(None))):
        return value
    if isinstance(value, (tuple, list)):
        return tuple(_option(item) for item in value)
    return repr(value)


#: The class attribute by which a learner declares its family to :func:`learner_family`. The
#: value ``"parametric"`` declares a fixed-dimension model that selects nothing from the data.
LEARNER_FAMILY_MARKER: Final[str] = "cleverly_learner_family"

#: The class attribute a density learner sets to ``"known"`` when it returns the exact
#: conditional density of the data's law rather than one fitted from the data.
DENSITY_MARKER: Final[str] = "cleverly_density"


def density_learner_family(learner: Any) -> Literal["known", "donsker", "adaptive"]:
    """The family of the treatment learner of an in-sample density-route policy fit.

    The in-sample interval of the density route reads the fitted density ratio, so it needs the
    density estimator in a Donsker class. ``"known"`` when the learner returns the law's exact
    density (its class declares :data:`DENSITY_MARKER` or :data:`LEARNER_FAMILY_MARKER` as
    ``"known"``), as the oracle learners of the shift studies do; ``"donsker"`` for a learned
    density that :func:`donsker` accepts, a parametric model among them; ``"adaptive"`` for any
    other learner, the default (``None``) included. A learned Donsker density is covered under
    the product-rate condition. Its standard error is conservative, not merely valid, only when
    it is a parametric maximum-likelihood fit and the outcome regression is misspecified: the
    influence function is then the efficient curve minus its projection on the treatment
    model's tangent space. A penalized or tuned density with a misspecified outcome regression
    leaves a first-order product term. The rows of the exact-density studies declare
    ``"known"`` and the learned-density rows ``"donsker"``, so each covers what its study
    measured: knowing the density and estimating it are different fits.

    Parameters
    ----------
    learner : object or None
        The treatment learner as passed to the estimator.

    Returns
    -------
    str
        ``"known"``, ``"donsker"`` or ``"adaptive"``.
    """
    reading = nuisance_class(learner)
    if reading == "known":
        return "known"
    return "donsker" if reading != "adaptive" else "adaptive"


def density_learner_kind(learner: Any) -> Literal["known", "learned"]:
    """The treatment learner of a cross-fitted density-route policy fit: known or learned.

    ``"known"`` when the learner's class declares :data:`DENSITY_MARKER` (or
    :data:`LEARNER_FAMILY_MARKER`) as ``"known"``, so it returns the law's exact density.
    ``"learned"`` for any other learner, the default (``None``) included. The library does not
    track nuisance estimators (X129): out of fold the interval rests on the rate condition,
    which the analyst checks, so no row reads the learner's class or settings.

    Parameters
    ----------
    learner : object or None
        The treatment learner as passed to the estimator.

    Returns
    -------
    str
        ``"known"`` or ``"learned"``.
    """
    return "known" if learner is not None and nuisance_class(learner) == "known" else "learned"


def density_bins_reading(estimator: Any) -> int | str:
    """The bin setting of a density-route fit: ``"rule"`` when unset, the declared count otherwise.

    Parameters
    ----------
    estimator : object
        The estimator.

    Returns
    -------
    int or str
        ``"rule"`` for ``density_bins=None`` (the library's bin rule at any sample size), or the
        declared count.
    """
    bins = getattr(estimator, "density_bins", None)
    return "rule" if bins is None else int(bins)


def _parametric_classes() -> tuple[type, ...]:
    """The learner classes that :func:`learner_family` reads as parametric without a marker."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from .learners.glm import GLM

    return (LogisticRegression, LinearRegression, GLM)


def _donsker_classes() -> tuple[type, ...]:
    """The learner classes :func:`nuisance_class` reads as ``"donsker"`` without a marker.

    Each fits inside one linear or generalized-linear class of the fixed design it is given,
    and selects at most a penalty or a stopping point, so its fit never leaves that class. A
    dummy estimator fits a constant.
    """
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.linear_model import (
        ElasticNet,
        ElasticNetCV,
        GammaRegressor,
        HuberRegressor,
        Lasso,
        LassoCV,
        LogisticRegressionCV,
        PoissonRegressor,
        Ridge,
        RidgeClassifier,
        RidgeClassifierCV,
        RidgeCV,
        TweedieRegressor,
    )

    from .learners._l1_logistic import L1Logistic
    from .learners.parametric import ParametricMechanism, ParametricOutcome

    return (
        DummyClassifier,
        DummyRegressor,
        ElasticNet,
        ElasticNetCV,
        GammaRegressor,
        HuberRegressor,
        Lasso,
        LassoCV,
        LogisticRegressionCV,
        PoissonRegressor,
        Ridge,
        RidgeClassifier,
        RidgeClassifierCV,
        RidgeCV,
        TweedieRegressor,
        L1Logistic,
        ParametricMechanism,
        ParametricOutcome,
    )


def _donsker_basis() -> tuple[type, ...]:
    """The pipeline transforms :func:`nuisance_class` reads as a fixed basis.

    The transforms of :func:`_fixed_basis_transforms`, and a spline basis, whose knots read the
    covariates only, so each row still maps to a fixed number of features. The ``t``-tier reader
    keeps its own list, so this one can widen without moving it.
    """
    from sklearn.preprocessing import SplineTransformer

    return (*_fixed_basis_transforms(), SplineTransformer)


NuisanceClass = Literal["parametric", "donsker", "known", "adaptive"]

#: The order :func:`nuisance_class` combines readings in: a combination reads its weakest part.
_CLASS_ORDER: Final[Mapping[str, int]] = {"known": 0, "parametric": 1, "donsker": 2, "adaptive": 3}


def _weakest(readings: Iterable[str]) -> str:
    """The weakest reading of several, with ``"known"`` and ``"parametric"`` joining as Donsker."""
    worst = max(readings, key=_CLASS_ORDER.__getitem__, default="adaptive")
    return "adaptive" if worst == "adaptive" else "donsker"


def nuisance_class(learner: Any) -> NuisanceClass:
    """What the theory can say of a nuisance learner's fit, for the support label.

    ``"known"``: the learner's class declares :data:`LEARNER_FAMILY_MARKER` or
    :data:`DENSITY_MARKER` as ``"known"``, so it returns the law's exact function.
    ``"parametric"``: the exact class is scikit-learn's ``LogisticRegression`` or
    ``LinearRegression`` or :class:`cleverly.learners.GLM`, or the class declares
    ``"parametric"``. These fits solve a regular score equation that a stacked variance can use.
    ``"donsker"``: the fit lies in a Donsker class but has no such score. That covers a
    penalized or penalty-selecting linear model (:func:`_donsker_classes`), a class that
    declares ``"donsker"``, a ``Pipeline`` of fixed-basis transforms (:func:`_donsker_basis`)
    before a step that reads better than adaptive, a :class:`~cleverly.learners.SuperLearner`
    whose explicit library reads that way throughout, and a plain tuple of learners (a hazard
    library) whose members all do. ``"adaptive"``: everything else, including the default
    library (``None``), trees, boosting, networks, a step that reads the outcome to choose
    features, and a search wrapper.

    A linear or GLM-link class of fixed dimension is VC-subgraph. With bounded covariates and
    coefficients bounded with probability tending to one it has a square-integrable envelope and
    is Donsker (van der Vaart and Wellner 1996, Sections 2.6 and 2.10). A Lipschitz map of a
    fixed, finite number of Donsker classes with bounded weights is Donsker, which covers a
    Super Learner with a fixed library: its convex, non-negative least-squares and logit-scale
    combinations are each such a map. Selecting a penalty keeps the fit in the class but loses
    the regular score, so a selecting fit reads ``"donsker"`` and not ``"parametric"``. An
    influence curve built from these fits is Donsker too only with the treatment mechanism
    bounded away from zero, which the fit's ``g_bounds`` give.

    Parameters
    ----------
    learner : object or None
        The learner as passed to the estimator, or a tuple of learners. ``None`` selects the
        default library.

    Returns
    -------
    str
        ``"parametric"``, ``"donsker"``, ``"known"`` or ``"adaptive"``.

    Examples
    --------
    >>> from sklearn.linear_model import LassoCV, LinearRegression
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from cleverly._support import nuisance_class
    >>> nuisance_class(LinearRegression())
    'parametric'
    >>> nuisance_class(LassoCV())
    'donsker'
    >>> nuisance_class(RandomForestRegressor())
    'adaptive'
    """
    from sklearn.pipeline import Pipeline

    from .learners.super_learner import SuperLearner

    if learner is None:
        return "adaptive"
    if isinstance(learner, tuple):
        return _weakest(nuisance_class(item) for item in learner) if learner else "adaptive"  # type: ignore[return-value]
    cls = type(learner)
    marker = getattr(cls, LEARNER_FAMILY_MARKER, None)
    if marker in ("known", "parametric", "donsker"):
        return marker
    if getattr(cls, DENSITY_MARKER, None) == "known":
        return "known"
    if cls in _parametric_classes():
        return "parametric"
    if cls in _donsker_classes():
        return "donsker"
    if cls is Pipeline:
        *transforms, (_, final) = learner.steps
        fixed = all(
            step is None or step == "passthrough" or type(step) in _donsker_basis()
            for _, step in transforms
        )
        if not fixed:
            return "adaptive"
        return _weakest([nuisance_class(final)])  # type: ignore[return-value]
    if cls is SuperLearner:
        library = learner.library
        if library is None:
            return "adaptive"
        candidates = [
            item[1] if isinstance(item, tuple) and len(item) == 2 else item for item in library
        ]
        return _weakest(nuisance_class(c) for c in candidates) if candidates else "adaptive"  # type: ignore[return-value]
    return "adaptive"


def donsker(learner: Any) -> bool:
    """Whether :func:`nuisance_class` reads ``learner`` as anything but ``"adaptive"``.

    Parameters
    ----------
    learner : object or None
        The learner as passed to the estimator.

    Returns
    -------
    bool
        ``True`` for a ``"parametric"``, ``"donsker"`` or ``"known"`` reading.
    """
    return nuisance_class(learner) != "adaptive"


def learner_family(learner: Any) -> Literal["parametric", "adaptive"]:
    """The family of a learner where a theorem stacks its score: ``"parametric"`` or ``"adaptive"``.

    ``"parametric"`` exactly when :func:`nuisance_class` reads ``"parametric"``: the exact class
    is scikit-learn's ``LogisticRegression`` or ``LinearRegression`` or
    :class:`cleverly.learners.GLM`, or the class declares :data:`LEARNER_FAMILY_MARKER` as
    ``"parametric"``. Every other learner is adaptive here, a Donsker one such as
    ``LogisticRegressionCV`` included: it can select its penalty, so it has no regular score to
    stack. The sites that stack a score (the cluster jackknife, the ``AdaptiveIPTW`` keys, the
    parametric g-formula rows) read this function.

    Parameters
    ----------
    learner : object or None
        The learner as passed to the estimator. ``None`` selects the default library.

    Returns
    -------
    str
        ``"parametric"`` or ``"adaptive"``.
    """
    return "parametric" if nuisance_class(learner) == "parametric" else "adaptive"


#: The qualifier of a clustered fit on the ``t`` tier whose nuisance learners include a
#: data-adaptive one (X54 part (h)). :func:`adaptive_nuisance` decides it. A row that does not
#: declare it still covers a fit that carries it (:data:`SOFT_QUALIFIERS`), so the qualifier
#: changes a label only through :func:`adaptive_nuisance_shortfall`.
ADAPTIVE_NUISANCE: Final[str] = "adaptive_nuisance"

#: The qualifier of a cross-fitted learned-rule fit whose variance leaves out the covariance
#: between folds (X332): ``fold_covariance=False``, fewer than three folds, a pair of folds without
#: which no rule can be fitted, or frozen rules replayed on other folds. No row declares it.
NO_FOLD_COVARIANCE: Final[str] = "no_fold_covariance"

#: The qualifier of an in-sample fit whose nuisance learners include one outside the Donsker
#: classes (:func:`donsker`), on any dependence tier (X129, B2). A row that does not declare it
#: still covers the fit (:data:`SOFT_QUALIFIERS`), so the qualifier changes a label only
#: through :func:`adaptive_nuisance_shortfall`.
IN_SAMPLE_ADAPTIVE: Final[str] = "in_sample_adaptive"

#: Qualifiers that a row which does not declare them still covers. Each records a property of
#: the fit that a registered study reads as a measured limit, not as a configuration the rows
#: must name.
#: The qualifier of a stacked TMLE fit that estimates its treatment mechanism and truncates it at
#: a fixed bound narrower than ``few-cluster-floor-stacked`` measured
#: (:func:`~cleverly._inference_status.measured_truncation`): its floor family is ``None``, so
#: the fit keeps the default point floor.
UNMEASURED_TRUNCATION: Final[str] = "unmeasured_truncation"

SOFT_QUALIFIERS: Final[frozenset[str]] = frozenset(
    {ADAPTIVE_NUISANCE, IN_SAMPLE_ADAPTIVE, UNMEASURED_TRUNCATION}
)

#: The reason a replicate fit or estimate below :data:`REPLICATE_DF_FLOOR` reads experimental (X2).
REPLICATE_BELOW_FLOOR_REASON: Final[str] = (
    f"This estimate reads fewer than {REPLICATE_DF_FLOOR} design degrees of freedom, on the "
    "design, on a declared baseline stratum or on the PSUs its own curve reads, below the "
    "smallest df the registered replicate-weight-tmle study measured."
)

#: What a ``supported`` interval still assumes (X129, 3.2): the row covers the configuration,
#: and the analyst brings the learners, so the rate condition on their fits is theirs to check.
RATE_CONDITION_SENTENCE: Final[str] = (
    "The interval assumes learner fits that converge fast enough (the rate condition); "
    "check them with result.assess()."
)

#: :data:`RATE_CONDITION_SENTENCE` for a structural nested mean model, whose assessment builds no
#: held-out nuisance report.
STRUCTURAL_RATE_CONDITION_SENTENCE: Final[str] = (
    "The interval assumes learner fits that converge fast enough (the rate condition). This "
    "method builds no held-out report of them: "
    "result.structural_diagnostics.learner_diagnostics holds the inner cross-validated risks of "
    "a Super Learner, of the first split only when the fit repeats, and is empty for a plain "
    "learner. Compare the learners on held-out rows yourself; no such check proves a rate."
)

_RATE_CONDITIONS: Final = (RATE_CONDITION_SENTENCE, STRUCTURAL_RATE_CONDITION_SENTENCE)

#: The theory reason of an in-sample ``t``-tier fit with an adaptive nuisance learner.
ADAPTIVE_IN_SAMPLE_REASON: Final[str] = (
    "Row {row} is measured with parametric nuisance learners only below 40 clusters, and an "
    "in-sample fit with an adaptive nuisance learner has no Donsker argument: each learner, "
    "and each Super Learner candidate, predicts from its fit to the full sample, so the "
    "residuals the interval reads shrink at any cluster count. Cross-fitting "
    "(cross_fit=True) removes that term, though below 40 clusters the label still covers no "
    "adaptive learner."
)

#: The reason of a cross-fitted ``t``-tier fit with an adaptive nuisance learner.
ADAPTIVE_UNMEASURED_REASON: Final[str] = (
    "Row {row} is measured with parametric nuisance learners only below 40 clusters, and the "
    "label does not cover an adaptive learner there: the analyst brings the learner and checks "
    "it. For information, few-cluster-adaptive-learners measured the default library "
    "cross-fitted: stacked TMLE at 10 to 40 clusters covered 0.937 to 0.953, and LTMLE at 20 "
    "clusters 0.941."
)

#: The reason of an in-sample fit with a nuisance learner outside the Donsker classes, off the
#: ``t`` tier (X129, B2).
IN_SAMPLE_ADAPTIVE_REASON: Final[str] = (
    "Row {row} covers this configuration, but the fit is in-sample and a learner it uses "
    "is outside the Donsker classes. Fitted and predicted on the same rows, "
    "the interval's remainder vanishes only for a Donsker class: a parametric or penalized "
    "fit, a fixed basis, or a fixed library of them. Cross-fit (cross_fit=True on a point "
    "fit, where a continuous outcome then needs q_bounds; n_folds of 5 or more on a "
    "longitudinal fit), or set cleverly_learner_family = 'donsker' on a learner class that "
    "is one."
)


def _fixed_basis_transforms() -> tuple[type, ...]:
    """The pipeline transforms :func:`nuisance_family` reads as a fixed basis.

    Each maps a row to a fixed number of features chosen by its settings, not by the data's
    outcome: a fixed-degree polynomial or interaction expansion, and a column standardization.
    """
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    return (PolynomialFeatures, StandardScaler)


def nuisance_family(learner: Any) -> Literal["parametric", "adaptive"]:
    """The family of a nuisance learner, with a Super Learner of parametric candidates parametric.

    :func:`learner_family` reads every Super Learner as adaptive, because it selects. For the
    few-cluster reading of X54 part (h) a Super Learner whose every candidate is parametric is
    a convex combination of finite-dimensional fits, which the registered parametric evidence
    covers. A Super Learner without a library uses the default library,
    which is adaptive. A scikit-learn ``Pipeline`` of fixed-basis transforms
    (:func:`_fixed_basis_transforms`) before a parametric final step is parametric too: a
    logistic regression on fixed pairwise interactions has a fixed dimension and selects
    nothing, so it is the fit the registered parametric evidence measures (the outcome learner
    of ``learned-rule-compositions``, for one). A pipeline with any other step is adaptive.

    Parameters
    ----------
    learner : object or None
        The learner as passed to the estimator. ``None`` selects the default library.

    Returns
    -------
    str
        ``"parametric"`` or ``"adaptive"``.

    Examples
    --------
    >>> from sklearn.tree import DecisionTreeRegressor
    >>> from cleverly._support import nuisance_family
    >>> from cleverly.learners import GLM, SuperLearner
    >>> nuisance_family(SuperLearner(library=[GLM(), GLM(family="gaussian")]))
    'parametric'
    >>> nuisance_family(SuperLearner(library=[GLM(), DecisionTreeRegressor()]))
    'adaptive'
    >>> nuisance_family(None)
    'adaptive'
    """
    from sklearn.pipeline import Pipeline

    from .learners.super_learner import SuperLearner

    if type(learner) is Pipeline:
        *transforms, (_, final) = learner.steps
        fixed = all(
            step == "passthrough" or type(step) in _fixed_basis_transforms()
            for _, step in transforms
        )
        return "parametric" if fixed and nuisance_family(final) == "parametric" else "adaptive"

    if type(learner) is SuperLearner:
        library = learner.library
        if library is None:
            return "adaptive"
        candidates = [
            item[1] if isinstance(item, tuple) and len(item) == 2 else item for item in library
        ]
        if candidates and all(learner_family(c) == "parametric" for c in candidates):
            return "parametric"
        return "adaptive"
    return learner_family(learner)


def adaptive_nuisance(learners: Iterable[Any]) -> bool:
    """Whether any learner a fit uses is data-adaptive, by :func:`nuisance_family`.

    Parameters
    ----------
    learners : iterable of object or None
        The learners the fit uses, as passed to the estimator, with each fallback resolved.

    Returns
    -------
    bool
        ``True`` when one of them is adaptive.
    """
    return any(nuisance_family(learner) == "adaptive" for learner in learners)


def default_library_learner(learner: Any) -> bool:
    """Whether ``learner`` is the default learner library.

    The default library is ``None``, or a SuperLearner with no library named.

    Parameters
    ----------
    learner : object or None
        The learner as passed to the estimator.

    Returns
    -------
    bool
        ``True`` for the default library.
    """
    from .learners.super_learner import SuperLearner

    return learner is None or (type(learner) is SuperLearner and learner.library is None)


def _adaptive_qualifiers(
    key: SupportKey, learners: Sequence[Any], in_sample: Sequence[Any] | None = None
) -> frozenset[str]:
    """The adaptive-learner qualifiers of a fit that uses ``learners``.

    ``adaptive_nuisance`` on a ``t``-tier key when one of ``learners`` is adaptive by
    :func:`nuisance_family` (X54 part (h), a frozen reader), and ``in_sample_adaptive`` on an
    in-sample key when one of ``in_sample`` (``learners`` when it is ``None``) is outside the
    Donsker classes by :func:`donsker` (X129, B2).
    """
    qualifiers = set()
    if key.dependence == "t" and adaptive_nuisance(learners):
        qualifiers.add(ADAPTIVE_NUISANCE)
    gated = learners if in_sample is None else in_sample
    if "in_sample" in key.splitting and not all(donsker(learner) for learner in gated):
        qualifiers.add(IN_SAMPLE_ADAPTIVE)
    return frozenset(qualifiers)


def _point_nuisance_learners(estimator: Any, data: Any) -> list[Any]:
    """The learners a point fit uses: outcome, then treatment, missingness and intermediate.

    The treatment learner is not used when the data declare the treatment probabilities, or by
    a direct Riesz fit. The
    missingness learner falls back to the treatment learner, as the estimator resolves it, and
    is used only with a missing outcome or treatment. The ``t``-tier reader reads this list;
    the Donsker gate reads :func:`_in_sample_learners`, which adds the reduced regressions.
    """
    used = [estimator.outcome_learner]
    treatment = getattr(estimator, "treatment_learner", None)
    # A direct Riesz fit learns its representer by minimum distance and fits no mechanism.
    direct = getattr(getattr(estimator, "representer", None), "kind", None) == "direct"
    if getattr(data, "known_treatment", None) is None and not direct:
        used.append(treatment)
    if getattr(data, "has_missing_outcome", False) or getattr(data, "has_missing_treatment", False):
        missingness = getattr(estimator, "missingness_learner", None)
        used.append(treatment if missingness is None else missingness)
    if getattr(data, "has_intermediate", False):
        # The intermediate's mechanism falls back to the treatment learner, as the fit does.
        intermediate = getattr(estimator, "intermediate_learner", None)
        used.append(treatment if intermediate is None else intermediate)
    return used


#: The C-TMLE strategies whose treatment mechanism is the package's own L1 logistic path.
_L1_MECHANISM_STRATEGIES: Final[frozenset[str]] = frozenset({"lasso", "derivative"})


def _in_sample_learners(estimator: Any, data: Any) -> list[Any]:
    """The learners whose class the Donsker gate reads on a point fit (X129, B2).

    Those of :func:`_point_nuisance_learners`, and the reduced regressions of a DR-TMLE or
    AdaptiveIPTW fit, each resolved as the estimator resolves it: an unset reduced outcome or
    mechanism-residual regression falls back to the outcome learner, and an unset reduced
    treatment regression to the treatment learner. DR-TMLE fits the treatment-side reduced
    regression on the fitted outcome regression even when the data declare the treatment
    probabilities, so that fallback is read whether or not the treatment learner is. The
    C-TMLE lasso and derivative strategies read no treatment learner.
    """
    used = _point_nuisance_learners(estimator, data)
    if hasattr(estimator, "_arm_decision"):
        decision = estimator._arm_decision(data)
        if decision is not None and decision.fallback:
            return used
    if getattr(estimator, "strategy", None) in _L1_MECHANISM_STRATEGIES and (
        getattr(data, "known_treatment", None) is None
    ):
        # The C-TMLE lasso and derivative strategies fit the treatment mechanism on their own
        # L1-penalized logistic path, a Donsker class, and read no treatment learner. A
        # derivative fit given its own (mechanism, partner) learners reads those instead;
        # declared probability arrays are not fitted.
        del used[1]
        candidates = getattr(estimator, "treatment_candidates", None)
        if estimator.strategy == "derivative" and candidates is not None:
            used.extend(learner for learner in candidates if hasattr(learner, "fit"))
    fallbacks = {
        "reduced_outcome_learner": "outcome_learner",
        "reduced_treatment_learner": "treatment_learner",
        "reduced_mechanism_residual_learner": "outcome_learner",
    }
    if hasattr(estimator, "reduced_families") and estimator.effect_modification is not None:
        families = estimator.reduced_families(data)
        fallbacks = {
            name: fallbacks[name]
            for name, family in zip(fallbacks, ("qr", "gr1", "gr2"), strict=True)
            if family in families
        }
    for name, fallback in fallbacks.items():
        if not hasattr(estimator, name):
            continue
        reduced = getattr(estimator, name)
        used.append(getattr(estimator, fallback, None) if reduced is None else reduced)
    return used


def _longitudinal_nuisance_learners(
    estimator: Any, data: Any, known_factors: Iterable[str]
) -> list[Any]:
    """The learners a longitudinal fit uses, with each fallback resolved as the estimator does.

    The pseudo-outcome learner falls back to the outcome learner, and the censoring learner to
    the treatment learner. A mechanism whose every factor the data declare known is not fitted.
    A Deep LTMLE joint learner fits every node's sequential mean, so it is reported as the
    outcome and the pseudo-outcome learner, and its heads supply each mechanism whose learner
    is unset, so it is reported there too. Under ``joint_initial="stack"`` the outcome and
    pseudo-outcome learners of the stacked recursion are reported as well.
    """
    known = set(known_factors)
    joint = getattr(estimator, "joint_learner", None)
    outcome = estimator.outcome_learner if joint is None else joint
    pseudo = getattr(estimator, "pseudo_learner", None) if joint is None else joint
    used = [outcome, outcome if pseudo is None else pseudo]
    treatment = getattr(estimator, "treatment_learner", None)
    if joint is not None:
        censoring = getattr(estimator, "censoring_learner", None)
        treatment = joint if treatment is None else treatment
        joint_censoring = joint if censoring is None else censoring
    decisions = [
        data.decision_name(time)
        for time in range(1, data.n_times + 1)
        if not data.is_held_node(time)
    ]
    if getattr(data, "treatment_held", False) or not set(decisions) <= known:
        used.append(treatment)
    censoring_names = list(getattr(data, "censoring_names", None) or ())
    if censoring_names and not set(censoring_names) <= known:
        if joint is not None:
            used.append(joint_censoring)
        else:
            censoring = getattr(estimator, "censoring_learner", None)
            used.append(treatment if censoring is None else censoring)
    if getattr(data, "eliminated", ()):
        competing = getattr(estimator, "competing_learner", None)
        if competing is not None:
            used.append(competing)
    if joint is not None and getattr(estimator, "joint_initial", "network") == "stack":
        # The stacked initial also fits the recursion's own sequential means on each fold.
        stacked = estimator.outcome_learner
        used += [stacked, stacked if estimator.pseudo_learner is None else estimator.pseudo_learner]
    return used


def _adaptive_iptw_learners(estimator: Any, data: Any) -> dict[str, str]:
    """The mechanism and reduced-regression options of an AdaptiveIPTW fit's key.

    ``mechanism_learner`` is ``"known"`` when every key's whole mechanism is declared and
    ``"estimated"`` otherwise: no row names a mechanism learner (X129), and an in-sample fit
    with one outside the Donsker classes takes the B2 shortfall through its qualifier.
    ``reduced_learner`` is ``"fixed_basis"`` when the reduced regression is parametric
    (:func:`learner_family`) and ``"selecting"`` otherwise, because the interval stacks its
    score.
    """
    mechanism = "known" if estimator._has_known_keys(data) else "estimated"
    reduced = estimator.reduced_outcome_learner
    if reduced is None:
        reduced = estimator.outcome_learner
    basis = "fixed_basis" if learner_family(reduced) == "parametric" else "selecting"
    return {"mechanism_learner": mechanism, "reduced_learner": basis}


def in_sample_learned_rule_learners(estimator: Any, data: Any) -> dict[str, str]:
    """The learner families of an in-sample learned-rule fit, as options of its key.

    The interval of an in-sample learned-rule fit (``cross_fit=False``, X11 (a)) needs the
    curve at the fitted rule, outcome regression and treatment model to lie in a Donsker
    class (condition C5a; van der Laan and Luedtke 2015, Theorem 5), which a Donsker learner
    gives (:func:`donsker`) and an adaptive one need not. So the key reads whether each learner
    the fit uses is Donsker: ``outcome_learner_family``, ``treatment_learner_family``
    (``"known"`` when the data declare the treatment probabilities, which the fit then does not
    learn), and ``rule_learner_family`` for a pseudo-outcome loss. An EP rule without a final
    learner reads ``"donsker"`` at a fixed sieve size, a fixed-dimension class, and at a size
    scheduled before the fit, a non-random sieve that meets C5a when its dimension :math:`k_n`
    grows slowly enough (roughly :math:`\\delta_n \\sqrt{k_n \\log n} \\to 0`, with
    :math:`\\delta_n` the fit's :math:`L^2` rate). It reads ``"adaptive"`` when the size is chosen
    by cross-validation, which selects it from the outcome. A cross-fitted learned-rule key
    holds none of them, so the rows of the cross-fitted studies keep matching their fits.

    Parameters
    ----------
    estimator : TMLE
        The estimator, with ``learned_rule`` set and ``cross_fit=False``.
    data : CausalData
        The prepared data.

    Returns
    -------
    dict of str to str
        Each option and its family, ``"donsker"``, ``"adaptive"`` or ``"known"``.
    """
    families = {
        "outcome_learner_family": _c5a(estimator.outcome_learner),
        "treatment_learner_family": (
            "known" if divides_by_declaration(data) else _c5a(estimator.treatment_learner)
        ),
    }
    rule = estimator.learned_rule
    if rule.loss == "ep" and rule.learner is None:
        # A fixed size is a fixed-dimension class, and a scheduled size a non-random sieve
        # that meets C5a under a growth condition; a size chosen by cross-validation is
        # selected from the outcome.
        cv = rule.sieve is None or rule.sieve.chosen_by_cv
        families["rule_learner_family"] = "adaptive" if cv else "donsker"
    elif rule.loss != "plug_in":
        families["rule_learner_family"] = _c5a(rule.learner)
    return families


def _c5a(learner: Any) -> str:
    """``"donsker"`` or ``"adaptive"``: the reading of condition C5a for one learner."""
    return "donsker" if donsker(learner) else "adaptive"


def _learner_type(learner: Any) -> type | None:
    """The class of a learner, or ``None`` when the estimator uses its default."""
    return None if learner is None else type(learner)


#: The target family of each arm-axis estimand, as the ids of the support inventory.
_ARM_FAMILIES: Final[Mapping[str, str]] = {
    "ey": "P1",
    "ey1": "P1",
    "ey0": "P1",
    "ate": "P1",
    "rr": "P2",
    "or": "P2",
    "att": "P3",
    "atc": "P3",
    "ey_obs": "P4",
    "par": "P4",
    "paf": "P4",
}

#: The target family of the value of the rule that the fit learned.
LEARNED_RULE_FAMILY: Final = "P11"

#: The target family of each other parameter axis. The regime axis is ``P5`` unless a
#: regime declares a known stochastic density, which makes it ``P6``.
_AXIS_FAMILIES: Final[Mapping[str, str]] = {
    "regime": "P5",
    "policy": "P7",
    "rr_tilt": "P8",
    "ipsi": "P9",
    "msm": "P10",
    "learned_rule": LEARNED_RULE_FAMILY,
    "effect_modification": "P13",
}


#: The target family of the value of the optimal rule (X11 (f)).  It shares the learned-rule
#: axis and arithmetic, and it is another target, so no ``P11`` row covers it.
OPTIMAL_RULE_FAMILY: Final = "P12"

#: Why every fit of the value of the optimal rule is experimental (X331).  The interval adds the
#: estimated regret of the fold rules.  The study ``learned-rule-optimal-regret`` finds the mean
#: addition at 81% to 111% of the mean regret at clear effects with an unpenalized model of fixed
#: terms, 62% to 173% at small effects, and 9% with a model that BIC picks.  At small effects it
#: measures coverage of .91 to .98 with a correct model, and .21 to .55 with one that BIC picks.
#: A label that read the unsettled share, or the size of the effects, would be read from the
#: sample whose interval it judges, and would select the samples whose interval misses.
OPTIMAL_RULE_REASON: Final = (
    "This fit targets the value of the optimal rule. Where effects are small its interval can "
    "miss that value more often than its level allows, and far more often with an outcome model "
    "that chooses its own terms. No number of the fit shows whether it does. An estimate's "
    "regret attribute, where the fit has one, holds what the interval adds for the gap between "
    "the learned rules and the best rule, and the share of rows on which the rule could go "
    "either way."
)

#: Why every fit of the learned rule's own value is experimental (X332).  The interval of a
#: cross-fitted fit adds the covariance between folds, and at small effects it covers a little
#: less than its level for a model with treatment-by-covariate terms and clearly less for one
#: without them.  A label that read the learner, or the size of the effects, would be read from
#: the sample whose interval it judges, and would select the samples whose interval misses.
LEARNED_RULE_REASON: Final = (
    "This fit targets the value of a rule that it learned from the data. Where effects are small "
    "its interval can miss that value more often than its level allows, and no number of the fit "
    "shows whether it does."
)

#: What :data:`LEARNED_RULE_REASON` adds on a cross-fitted fit that carries
#: :data:`NO_FOLD_COVARIANCE`.
NO_FOLD_COVARIANCE_REASON: Final = (
    "Its standard error also leaves out the covariance between the folds that learned the rule."
)

#: The names of the values beside a learned rule in one fit, whose rules are fixed, so
#: :data:`LEARNED_RULE_REASON` is not theirs.  The label is ``experimental`` all the same, because
#: no registered row covers a fit of the family.
_FIXED_RULE_VALUES: Final = ("ey_known_regime", "ey_natural_course")

#: Why a value of :data:`_FIXED_RULE_VALUES` is experimental.
FIXED_BESIDE_LEARNED_REASON: Final = (
    "This fit also learns a treatment rule from the data, and no registered row covers a fit with "
    "a learned rule. Request this value in a fit of its own to read its label there."
)


def stochastic_comparators(regimes: Sequence[Any]) -> bool:
    """Whether a known regime beside a learned rule is not a ``Static`` level or a known ``Rule``.

    A whitelist, by exact type: a subclass of either, a ``Stochastic`` and a user-written
    known density all count, because only the two shipped one-hot kinds reduce to a column
    the ``learned-rule-contrast`` study measured.

    Parameters
    ----------
    regimes : sequence
        The known regimes of ``interventions=``.

    Returns
    -------
    bool
        ``True`` when some regime is outside the whitelist.
    """
    from .interventions import Rule, Static

    def one_hot(item: Any) -> bool:
        if type(item) is Static:
            return True
        return type(item) is Rule and getattr(item, "rule_kind", None) == "known"

    return not all(one_hot(item) for item in regimes)


#: The target family of the log-CRR projection (P1 part (a)).  It shares the
#: effect-modification axis with the CATE projection (``P13``), and its fluctuation
#: alternates with the projection, so no ``P13`` row covers it.
LOG_CRR_PROJECTION_FAMILY: Final = "P14"


def _point_families(estimator: Any, estimands: Sequence[str]) -> frozenset[str]:
    """The target families of a point fit: its parameter axis and, on the arm axis, its names.

    On the learned-rule axis, a fit of the value of the optimal rule is :data:`OPTIMAL_RULE_FAMILY`.
    The estimator's own declaration decides it, so a retarget that names only the contrast or a
    known regime keeps the family of its fit.
    On the effect-modification axis, a log-CRR projection is :data:`LOG_CRR_PROJECTION_FAMILY`.
    """
    axis = str(estimator._axis)
    if axis == "arm":
        return frozenset(_ARM_FAMILIES.get(str(name), f"?{name}") for name in estimands)
    if axis == "learned_rule":
        from .interventions.learned import optimal_rule_requested

        if optimal_rule_requested(estimator) or "ey_optimal_rule" in estimands:
            return frozenset({OPTIMAL_RULE_FAMILY})
    if axis == "effect_modification" and "log_crr_projection" in estimands:
        return frozenset({LOG_CRR_PROJECTION_FAMILY})
    if axis == "regime" and any(
        type(item).__name__ == "Stochastic" for item in estimator.interventions
    ):
        return frozenset({"P6"})
    return frozenset({_AXIS_FAMILIES[axis]})


def _outcome(data: Any, q_bounds: Any) -> tuple[str, ...]:
    """The outcome family, and for a non-binary outcome whether its support is declared."""
    if str(data.family) == "binomial":
        return ("binomial",)
    return (str(data.family), "bounded" if q_bounds is not None else "unbounded")


def _unequal_clusters(data: Any) -> bool:
    """Whether ``data`` declares clusters whose sizes are not all equal."""
    import numpy as np

    cluster = getattr(data, "cluster", None)
    if cluster is None:
        return False
    _, sizes = np.unique(np.asarray(cluster), return_counts=True)
    return bool(sizes.min() != sizes.max())


def _stopping_options(estimator: Any) -> dict[str, str]:
    """The stopping rule of a fit and, under a declared rule, its step bound and iterate.

    Under ``stopping="relative"`` the walk stops only where the score equation is solved to
    ``tol``, so a step bound or ``iterate="best"`` leaves the estimator the default one (see
    :mod:`cleverly.estimators._option_support`) and the key records the defaults. Under a
    declared rule the walk stops early, where the bound and the reported iterate move the
    estimate, so the key records them. A relative walk that a small bound holds back from the
    solution stops at ``max_iter`` instead; the score condition, not the key, then labels the fit
    experimental (:func:`longitudinal_score_reason` for a longitudinal fit).
    """
    stopping = str(getattr(estimator, "stopping", "relative"))
    if stopping == "relative":
        return {"stopping": stopping, "step_bound": "none", "iterate": "last"}
    if getattr(estimator, "step_bound", None) is None:
        bound = "none"
    else:
        bound = "search" if getattr(estimator, "step_search", True) else "fixed"
    return {
        "stopping": stopping,
        "step_bound": bound,
        "iterate": str(getattr(estimator, "iterate", "last")),
    }


def point_scheme(estimator: Any) -> str:
    """The splitting scheme of a point-treatment fit, the first entry of its key's ``splitting``.

    Parameters
    ----------
    estimator : TMLE
        The estimator, as constructed.

    Returns
    -------
    str
        ``"in_sample"``, ``"stacked"``, ``"fold_evaluated"``, ``"fold_targeted"`` or
        ``"fold_targeted_evaluated"``.
    """
    if not estimator.cross_fit:
        return "in_sample"
    folded = estimator.targeting_scheme != "pooled"
    if estimator.cv_evaluation:
        return "fold_targeted_evaluated" if folded else "fold_evaluated"
    return "fold_targeted" if folded else "stacked"


def point_splitting(estimator: Any, combined_splits: int | None = None) -> tuple[str, ...]:
    """The splitting axis shared by the point key and the cached density route.

    ``combined_splits`` is the number of distinct splits the fit combines, which copies among
    frozen splits can bring below ``repeats``; ``None`` reads ``repeats``.
    """
    splitting = [point_scheme(estimator)]
    if (estimator.repeats if combined_splits is None else combined_splits) != 1:
        splitting.append("repeated")
        frozen = estimator._frozen_folds
        if combined_splits is not None and frozen is not None and combined_splits < len(frozen):
            # Copies beside other splits weight the aggregate, which no study measured.
            splitting.append("copied_splits")
    if estimator.split_plan is not None:
        splitting.append("supplied_plan")
    return tuple(splitting)


def point_interval_floor(estimator: Any, data: Any) -> int:
    """The interval floor of a point-treatment fit, read from its configuration before any learner.

    It reads what :func:`point_key` reads for :func:`floor_family`, so the status an estimator
    stamps and the dependence tier of its key agree. The treatment mechanism does not enter
    for TMLE: the floor study measures each TMLE family with a declared and an estimated
    mechanism, and a count passes only when both do.

    Parameters
    ----------
    estimator : TMLE
        The estimator, as constructed.
    data : CausalData
        The prepared data.

    Returns
    -------
    int
        The floor of the fit's floor family, or
        :data:`~cleverly._inference_status.DEFAULT_POINT_INTERVAL_CLUSTERS`.
    """
    return cluster_interval_floor(point_fit_floor_family(estimator, data), longitudinal=False)


def point_fit_floor_family(estimator: Any, data: Any) -> str | None:
    """The floor family of a point-treatment fit, read from its configuration before any learner.

    Parameters
    ----------
    estimator : TMLE
        The estimator, as constructed.
    data : CausalData
        The prepared data.

    Returns
    -------
    str or None
        A key of :data:`~cleverly._inference_status.CLUSTER_INTERVAL_FLOORS`, or ``None`` for a
        configuration no floor study measured.
    """
    method = str(getattr(estimator, "_assessment_method", type(estimator).__name__))
    foldwise = getattr(estimator, "_foldwise", None)
    return point_floor_family(
        method,
        point_scheme(estimator),
        repeated=getattr(estimator, "repeats", 1) != 1,
        known_mechanism=divides_by_declaration(data),
        foldwise=bool(foldwise()) if callable(foldwise) else False,
        truncation_measured=measured_truncation(getattr(estimator, "g_bounds", "auto")),
    )


def _calibrates_variance_of(estimator: Any, data: Any) -> bool:
    """Whether ``estimator`` reads its curve at the calibrated variance propensity on ``data``.

    The fit-level half of ``TMLE._variance_mechanism``'s test (X151-F18): an engine that
    calibrates, on an estimated mechanism of a discrete treatment read at its arms. A
    declared or tilted mechanism, regimes, policies, incremental effects, an MSM, effect
    modification, a learned rule, an intermediate, a missing treatment and the composite
    missing-data route read their own curve, which ``calibrate_propensity`` does not move.
    """
    if not getattr(estimator, "_calibrates_variance", False):
        return False
    if (
        getattr(data, "treatment_kind", None) != "discrete"
        or getattr(data, "is_continuous_treatment", False)
        or getattr(data, "known_treatment", None) is not None
        or getattr(data, "has_intermediate", False)
        or getattr(data, "has_missing_treatment", False)
        or estimates_declared_tilt(data)
    ):
        return False
    if any(
        getattr(estimator, name, None)
        for name in (
            "interventions",
            "policies",
            "incremental",
            "msm",
            "effect_modification",
            "learned_rule",
        )
    ):
        return False
    from .estimators.composite import missing_data_route

    return missing_data_route(estimator, data) != "composite"


def _submodel_alpha(value: Any) -> float | Fraction:
    """Preserve the exact bound across NumPy widths and rational inputs."""
    # Mixed NumPy equality can round the study value down to the fit's precision.
    # Conversely a wider value can round to a measured bound on conversion to float.
    exact = (
        Fraction(*value.as_integer_ratio())
        if hasattr(value, "as_integer_ratio")
        else Fraction(value)
    )
    widened = float(exact)
    return widened if exact == widened else exact


def point_key(
    estimator: Any, data: Any, estimands: Sequence[str], *, fits_outcome: bool | None = None
) -> tuple[SupportKey, dict[str, type | None]]:
    """The key and the learner classes of a point-treatment fit.

    Parameters
    ----------
    estimator : TMLE
        The estimator, as constructed. It is read and never modified.
    data : CausalData
        The prepared data.
    estimands : sequence of str
        The resolved estimand names the fit reports.
    fits_outcome : bool or None, default None
        Whether a retarget uses fitted outcome regressions. Omit for an initial fit.

    Returns
    -------
    tuple of SupportKey and dict
        The key, and the learner class per nuisance role (``None`` for a default learner).
    """
    method = str(getattr(estimator, "_assessment_method", type(estimator).__name__))
    engine: tuple[str, ...] = (method,)
    if method == "collaborative_tmle":
        engine += (str(estimator.strategy), str(estimator.oat_design))
        from .estimators.ctmle import per_arm_parametric_support

        if per_arm_parametric_support(estimator, data).admitted:
            # The stacked curve of X58 is another estimator of the interval, so it is its own
            # engine: a row for it never matches a per-arm fit that keeps the shipped curve.
            engine += ("parametric_stack",)

    realized_folds, combined_splits = estimator._realized_splits(data)
    splitting = point_splitting(estimator, combined_splits)
    scheme = splitting[0]
    missing: list[str] = []
    if data.has_missing_outcome:
        missing.append("outcome")
    if data.has_missing_treatment:
        missing.append("treatment")
    if data.has_intermediate:
        missing.append("intermediate")

    if data.treatment_kind == "vector":
        # A vector with a dose has no arms, and its one-column readers refuse (X31).
        treatment: tuple[str, ...] = ("vector",)
    elif data.is_continuous_treatment:
        treatment = ("continuous",)
    else:
        treatment = ("binary",) if data.n_arms == 2 else (f"arms{data.n_arms}",)

    qualifiers = set()
    if data.has_strata:
        qualifiers.add("strata")
    if divides_by_declaration(data):
        qualifiers.add("known_mechanism")
    if (
        scheme == "stacked"
        and str(getattr(estimator, "_assessment_method", type(estimator).__name__)) == "tmle"
        and not divides_by_declaration(data)
        and not measured_truncation(getattr(estimator, "g_bounds", "auto"))
    ):
        # X54 part (j): the stacked floor holds for an estimated mechanism at the bounds
        # few-cluster-floor-stacked measured. The qualifier keeps the dependence tier on the
        # default floor, as point_fit_floor_family keeps the stamped status.
        qualifiers.add(UNMEASURED_TRUNCATION)
    if estimates_declared_tilt(data):
        # ``mechanism_law="sample"`` beside tilting weights: the mechanism is the declaration
        # times a weighted classification, a construction of its own, so only a row of a study
        # of that route covers it, and its rows never cover an ordinary weighted fit.
        qualifiers.add("tilted_mechanism")
    if unbalanced_psu_folds(estimator, data):
        # Karim's (C2) balance is not met as stated, so no replicate row covers the fit (X2).
        qualifiers.add("unbalanced_psu_folds")
    if getattr(estimator, "learned_rule", None) is not None and _unequal_clusters(data):
        # Unequal sizes that depend on the outcome put a ratio bias in the fold-evaluated point,
        # so a learned-rule row never covers unequal sizes unless it declares them.
        qualifiers.add("unequal_clusters")
    known_regimes = tuple(getattr(estimator, "interventions", None) or ())
    natural_course = getattr(estimator, "natural_course", None)
    if getattr(estimator, "learned_rule", None) is not None and (
        known_regimes or natural_course is not None
    ):
        # A comparator beside a learned rule (X11 (c)) adds values and contrasts that no
        # learned-rule row measured, so a row covers such a fit only if it declares them.
        qualifiers.add("known_regimes")
        if stochastic_comparators(known_regimes):
            # A known Rule reduces bit for bit to a one-hot column, as a static comparator is. A
            # density that is not one-hot changes the column's clever covariate and its
            # covariance with the learned column, so only a row that declares it covers it.
            qualifiers.add("known_stochastic_regimes")
        if natural_course is not None:
            qualifiers.add("natural_course")
    if not getattr(estimator, "calibrate_propensity", True) and _calibrates_variance_of(
        estimator, data
    ):
        # The rows of TMLE measure the interval at the calibrated variance
        # propensity (X151-F18). The curve at the fitted mechanism runs short where few treated
        # rows sit in a large low-propensity region, so only a row that declares it covers it.
        # A fit that never calibrates reads the same curve either way and keeps its rows.
        qualifiers.add("raw_propensity_variance")
    loss = getattr(getattr(estimator, "learned_rule", None), "loss", "plug_in")
    if loss != "plug_in":
        # A learned-rule row of the plug-in rule never covers a fit whose rule a blip, a
        # classification learner or the EP curve sets (X11 (g), P1 (c)).
        qualifiers.add(f"rule_learner_{loss}")

    if _declines_fold_covariance(estimator, scheme):
        qualifiers.add(NO_FOLD_COVARIANCE)

    options: dict[str, Any] = {
        "fluctuation": estimator.fluctuation,
        "targeting": estimator.targeting,
        "target_weights": estimator.target_weights,
        **_stopping_options(estimator),
        "outcome_by_arm": bool(getattr(estimator, "outcome_by_arm", False)),
        "conditional_form": str(getattr(estimator, "conditional_form", "arm_mean")),
        "patience": getattr(estimator, "patience", None) is not None,
        "treatment_adjustment": getattr(data, "treatment_covariate_names", None) is not None,
    }
    if getattr(estimator, "cluster_variance", "influence_curve") == "jackknife":
        # The delete-one-cluster jackknife is another variance of the interval (X54 (c)). No
        # registered row lists it, so the fit reads experimental until its study registers.
        options["cluster_variance"] = "jackknife"
    if getattr(data, "replicates", None) is not None:
        # A replicate design replaces the variance of every estimate (X2): its type and route
        # are what a replicate row measured.
        options["replicate_type"] = data.replicates.type
        options["replicate_variance"] = getattr(estimator, "replicate_variance", "linearized")
    if method == "drtmle":
        for name in ("guard", "reduction", "update_order", "randomized"):
            options[name] = getattr(estimator, name)
        # The construction that runs: only a guarded, cross-fitted fit builds the foldwise
        # slabs, and every other fit runs the one in-sample or unguarded path.
        options["guard"] = estimator.guard_in_force(data)
        options["reduced_crossfit"] = "foldwise" if estimator._foldwise(data) else "pooled"
        options["evaluation"] = estimator.evaluation is not None
    if method == "adaptive_iptw":
        # The two forms are two estimators of one target, so a row of one never covers a
        # fit of the other. The learner families decide which theorem conditions the fit can
        # meet, so a row of parametric learners never covers a boosted or default fit.
        options["form"] = estimator.form
        options |= _adaptive_iptw_learners(estimator, data)
    if getattr(estimator, "learned_rule", None) is not None and scheme == "in_sample":
        # X11 (a): the in-sample interval needs condition C5a, a Donsker class, which the
        # learner families decide. Only this scheme keys them, so the rows of the cross-fitted
        # learned-rule studies, whose outcome learner is a Pipeline, keep matching their fits.
        options |= in_sample_learned_rule_learners(estimator, data)
    direct_riesz = method == "riesz_tmle" and estimator.representer.kind == "direct"
    if str(estimator._axis) == "policy" and not direct_riesz:
        # A direct Riesz fit learns its representer without a ratio route or a density, so
        # its key names neither; its policy_form option says what its label reads.
        # The policy density ratio changes the clever covariate, so a classifier fit never
        # matches a row whose study fitted the density route.
        # A ratio left unset reads the route it resolves to on this data.
        options["ratio"] = estimator.ratio_route(data).route
        if (
            options["ratio"] == "density"
            and scheme == "in_sample"
            and (treatment == ("vector",) or data.is_continuous_treatment)
        ):
            # The in-sample interval of the density route reads the fitted density ratio,
            # and the shift studies give the method the exact density. An adaptive density
            # has no Donsker argument in sample (X121, X129), so the key reads whether the
            # density is known, a learned Donsker fit, or adaptive.
            options["density_learner_family"] = density_learner_family(estimator.treatment_learner)
        elif (
            options["ratio"] == "density"
            and scheme != "in_sample"
            and treatment != ("vector",)
            and data.is_continuous_treatment
        ):
            # Out of fold a learned density rests on the rate condition (X129), so the key reads
            # only whether the density is known or learned, and the bin setting, a part of the
            # library's binned density.
            options["density_learner"] = density_learner_kind(estimator.treatment_learner)
            options["density_bins"] = density_bins_reading(estimator)
        from .estimators._tuned_policies import declares_tuned
        from .interventions.policy import declares_fitted, tuned_maps

        declared = tuple(getattr(estimator, "policies", None) or ())
        if declares_tuned(declared):
            # A cap tuned on the data adds a derivative term to the curve, so a row of declared
            # caps never covers it. Only the point-mtp-tuning rows (X75) do.
            options["tuned_cap"] = True
            atoms = data.component_atoms if data.treatment_components is not None else {}
            if any(
                (data.dose_atoms if component is None else atoms.get(component))
                for policy in declared
                for component, _, _ in tuned_maps(policy)
            ):
                # The tuner and the derivative term read the atoms apart (X75 part (a)), so a
                # row of a tuned cap on a dose with no atoms never covers it.
                options["tuned_atoms"] = True
        if declares_fitted(declared):
            # A fitted policy is a fold-average parameter (X75 part (e)), so a row of
            # declared policies never covers it.
            options["fitted_policy"] = True

    options |= split_options(
        realized_folds,
        repeats=combined_splits,
        fold_evaluated=scheme != "stacked",
        mean_combined=estimator.crossfit_plan(data).aggregate == "mean",
    )

    two_phase = getattr(data, "two_phase", None)
    if two_phase is not None:
        # A declared sampling probability is known; a fitted one adds the sampling model's
        # score to the curve. That is a different influence curve, not a learner's class, so
        # a row of one route never covers the other. No key reads the sampling or phase-one
        # learner (X129: no row certifies a nuisance learner).
        options["sampling"] = two_phase.route
        # User weights on top of the design's own: no two-phase cell passed weights=, so a
        # fit with non-constant ones matches no row (X151-F12). Constant weights rescale to
        # the unweighted fit.
        user = np.asarray(two_phase.user_weights, dtype=float)[np.asarray(two_phase.phase_two)]
        if user.size and float(np.ptp(user)) > 1e-12 * float(np.max(np.abs(user))):
            options["user_weights"] = "non_constant"
    case_control = getattr(data, "case_control", None)
    if case_control is not None:
        # A prevalence declared with a standard error adds its term to the curve, which no
        # case-control cell measured, so a row of an exact prevalence never covers it.
        options["prevalence"] = "estimated" if case_control.prevalence_se > 0.0 else "declared"

    if method == "riesz_tmle":
        options |= riesz_options(**estimator.support_options(data))
    tilts = tuple(getattr(estimator, "incremental", None) or ())
    if tilts:
        # X157-F3: a tilt reads its row only up to the factor ratio the row's study measured.
        from .interventions.incremental import tilt_ratio

        levels = getattr(data, "treatment_levels", None)
        options["tilt_ratio"] = max(tilt_ratio(tilt, levels) for tilt in tilts)

    keyed = {name: _option(value) for name, value in options.items()}
    # Omission encodes "auto". A number changes the fit, so it matches no row without it.
    if estimator.alpha != "auto" and estimator._uses_submodel_alpha(
        data, estimands, fits_outcome=fits_outcome
    ):
        keyed["submodel_alpha"] = _submodel_alpha(estimator.alpha)
    key = SupportKey(
        kind="point",
        engine=engine,
        family=_point_families(estimator, estimands),
        outcome=_outcome(data, estimator.q_bounds),
        missing=tuple(missing) or ("complete",),
        treatment=treatment,
        weighting=_weighting(data),
        splitting=splitting,
        dependence="",
        qualifiers=frozenset(qualifiers),
        options=tuple(sorted(keyed.items())),
    )
    key = _with_dependence(key, data)
    # X54 part (h): the clustered evidence of every row fits parametric nuisances; X129 B2:
    # an in-sample fit needs Donsker nuisances.
    adaptive = _adaptive_qualifiers(
        key, _point_nuisance_learners(estimator, data), _in_sample_learners(estimator, data)
    )
    if (
        method == "drtmle"
        and estimator.effect_modification is not None
        and "in_sample" in key.splitting
        and estimator.guard_in_force(data)
    ):
        from sklearn.pipeline import Pipeline

        learner = estimator.reduced_outcome_learner
        if learner is None:
            learner = estimator.outcome_learner
        fixed = True
        if type(learner) is Pipeline:
            *steps, (_, learner) = learner.steps
            fixed = all(type(step) in _fixed_basis_transforms() for _, step in steps)
        if not fixed or not (
            type(learner) in _parametric_classes() + _donsker_classes()
            or getattr(type(learner), LEARNER_FAMILY_MARKER, None)
            in ("known", "parametric", "donsker")
        ):
            adaptive = adaptive | {IN_SAMPLE_ADAPTIVE}
    key = replace(key, qualifiers=key.qualifiers | adaptive)
    learners = {
        "outcome": _learner_type(estimator.outcome_learner),
        "treatment": _learner_type(estimator.treatment_learner),
        "missingness": _learner_type(estimator.missingness_learner),
        "intermediate": _learner_type(estimator.intermediate_learner),
    }
    return key, learners


#: The regimen kinds of a longitudinal key: a static or dynamic regimen, a known stochastic
#: policy, a modified treatment policy, an odds tilt and a regimen learned in each training
#: fold (X11 (b)).
REGIMEN_KINDS: Final[tuple[str, ...]] = (
    "static",
    "stochastic",
    "mtp",
    "tilt",
    "learned",
    "separable",
    "rule",
)


def regimen_kinds(plans: Iterable[Any], *, simulated_rules: bool = False) -> frozenset[str]:
    """The kinds of regimen in resolved longitudinal plans.

    Parameters
    ----------
    plans : iterable of RegimenPlan
        The resolved plans. Each one is read for ``has_mtp``, ``has_tilt`` and ``has_policy``.
    simulated_rules : bool, default=False
        Whether the fit evaluates a rule on simulated histories, as the parametric g-formula
        does.  A plan with a rule node is then ``rule`` instead of ``static``.

    Returns
    -------
    frozenset of str
        Members of :data:`REGIMEN_KINDS`. A plan with no policy node is ``static``. A plan
        with a policy node and no modified treatment policy or tilt is ``stochastic``. A plan of
        a :class:`~cleverly.longitudinal.LearnedRegimen` is ``learned``.  A fit with a
        :class:`~cleverly.longitudinal.Separable` adds ``separable`` itself: its static arms go
        through the factor-wise engine, so no static-arm row covers them.

        An estimator that reads a rule on observed histories (LTMLE, SDR, ICE, IPW) follows it
        through the indicator that the observed treatment equals the rule's, the mechanism of a
        fixed plan, so a known deterministic rule shares the ``static`` key there.  A forward
        simulation instead evaluates the rule on simulated covariates, so each covariate model
        reaches the estimate through the treatment it assigns, which no fixed plan exercises.
        With ``simulated_rules`` such a plan is ``rule``, and only a row with a rule cell
        covers it.
    """
    kinds: set[str] = set()
    for plan in plans:
        if getattr(getattr(plan, "regimen", None), "learned", False) is True:
            kinds.add("learned")
            continue
        mtp, tilt = bool(plan.has_mtp), bool(plan.has_tilt)
        if mtp:
            kinds.add("mtp")
        if tilt:
            kinds.add("tilt")
        rule = simulated_rules and bool(getattr(getattr(plan, "regimen", None), "has_rule", False))
        if rule:
            kinds.add("rule")
        if not (mtp or tilt):
            if plan.has_policy:
                kinds.add("stochastic")
            elif not rule:
                kinds.add("static")
    return frozenset(kinds)


def regimen_tilt_measures(
    regimens: Iterable[Any], data: Any
) -> tuple[float | None, tuple[float, float] | None]:
    """The tilt ratio and the ``RiskRatioTilt`` delta range of a longitudinal fit's regimens.

    Parameters
    ----------
    regimens : iterable
        The fit's regimens; each one's ``plan`` holds its nodes. A plan of one node applies
        it at every node.
    data : LongitudinalData
        The prepared panel, read for each node's ``treatment_levels``.

    Returns
    -------
    tuple
        The largest :func:`~cleverly.interventions.incremental.tilt_ratio` over every
        :class:`~cleverly.interventions.Incremental` node, or ``None`` without one; and the
        smallest and largest delta over every
        :class:`~cleverly.interventions.RiskRatioTilt`, a component of a
        :class:`~cleverly.interventions.JointPolicy` included, or ``None`` without one.
    """
    from .interventions.incremental import Incremental, tilt_ratio
    from .interventions.policy import JointPolicy, RiskRatioTilt

    node_levels = tuple(getattr(data, "treatment_levels", ()) or ())
    ratios: list[float] = []
    deltas: list[float] = []

    def visit(node: Any, levels: Sequence[tuple[Any, ...]]) -> None:
        if isinstance(node, Incremental):
            if levels:
                ratios.extend(tilt_ratio(node, labels) for labels in levels)
            else:
                ratios.append(tilt_ratio(node))
        elif isinstance(node, RiskRatioTilt):
            deltas.append(float(node.delta))
        elif isinstance(node, JointPolicy):
            for part in node.components.values():
                for inner in part.values() if isinstance(part, Mapping) else (part,):
                    visit(inner, ())

    for regimen in regimens:
        plan = tuple(getattr(regimen, "plan", ()) or ())
        for position, node in enumerate(plan):
            if len(plan) == 1:
                levels = node_levels
            elif position < len(node_levels):
                levels = (node_levels[position],)
            else:
                levels = ()
            visit(node, levels)
    return (
        max(ratios) if ratios else None,
        (min(deltas), max(deltas)) if deltas else None,
    )


def _resolved_ratio(estimator: Any, data: Any) -> str:
    """The route a fit reads its policy ratio by: ``ratio=None`` as it resolves on ``data``."""
    route = getattr(estimator, "ratio_route", None)
    if route is None:
        return str(getattr(estimator, "ratio", "density"))
    return str(route(data).route)


def declares_dose_atoms(data: Any) -> bool:
    """Whether any node of a panel declares a dose atom, a vector node's components included.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.

    Returns
    -------
    bool
        ``True`` if a node, or a component of a vector node, has a declared atom.
    """
    for node in getattr(data, "dose_atoms", ()) or ():
        for entry in node:
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
                if entry[1]:
                    return True
            else:
                return True
    return False


def longitudinal_key(
    estimator: Any,
    data: Any,
    *,
    outcome_kind: str,
    outer_folds: int,
    repeats: int,
    known_factors: Iterable[str],
    known_nodes: Iterable[str],
    has_msm: bool,
    regimen_kinds: Iterable[str],
    tuned_cap: bool = False,
    tuned_atoms: bool = False,
    fitted_policy: bool = False,
    separable_first: int | None = None,
    tilt_ratio: float | None = None,
    rr_delta: tuple[float, float] | None = None,
) -> tuple[SupportKey, dict[str, type | None]]:
    """The key and the learner classes of a longitudinal fit.

    Parameters
    ----------
    estimator : LTMLE
        The estimator. It is read and never modified.
    data : LongitudinalData
        The prepared panel.
    outcome_kind : str
        ``"end_of_study"``, ``"survival"``, ``"competing"`` or ``"repeated"``.
    outer_folds : int
        The fewest realized folds of the fit's splits, ``1`` for an in-sample fit. The rows, the
        clusters or the design strata can cap ``n_folds``, and a frozen refit keeps its own.
    repeats : int
        How many splits the reported median combines.
    known_factors : iterable of str
        The treatment and censoring columns whose factor the data declares known. They decide
        which mechanism learners the fit uses; the key does not hold them.
    known_nodes : iterable of str
        The same factors as qualifiers, ``known_treatment@t`` or ``known_censoring@t`` by role
        and 1-based node. The key holds these, so a fit's label does not depend on its column
        names.
    has_msm : bool
        Whether the fit reports working-model coefficients.
    regimen_kinds : iterable of str
        The kinds of regimen the fit reports: members of :data:`REGIMEN_KINDS`.
    tuned_cap : bool, default False
        Whether a regimen has a policy cap tuned on the data. The cap adds a derivative term to
        the curve, so only a row of a tuned-cap study covers it.
    tuned_atoms : bool, default False
        Whether a tuned cap moves a dose with declared atoms. The tuner's influence function
        and the derivative term then read the continuous part and the atoms apart (X75 part
        (a)), so only a row of a study at atoms covers it.
    fitted_policy : bool, default False
        Whether a regimen has a :class:`~cleverly.interventions.FittedPolicy` node, a
        fold-average parameter that only a row of a fitted-policy study covers.
    separable_first : int or None, default None
        The cause a ``Separable`` regimen counts first, as its 1-based position among the
        data's causes, or ``None`` without one. Swapping the order changes which hazard the
        factor-wise engine reads first in each interval, so a study of one order covers only
        that order. The key holds the position and not the label, which no row can name.
    tilt_ratio : float or None, default None
        The largest :func:`~cleverly.interventions.incremental.tilt_ratio` over the fit's
        odds-tilt nodes (:func:`regimen_tilt_measures`), or ``None`` without one.
    rr_delta : tuple of float or None, default None
        The smallest and largest delta of the fit's ``RiskRatioTilt`` nodes, or ``None``.

    Returns
    -------
    tuple of SupportKey and dict
        The key, and the learner class per nuisance role (``None`` for a default learner).
    """
    cross_fitted = outer_folds > 1
    levels = tuple(
        kind if kind != "categorical" else str(len(node))
        for kind, node in (
            (data.node_kind(time), node) for time, node in enumerate(data.treatment_levels, 1)
        )
    )
    regimen_kinds = tuple(regimen_kinds)
    # ``SurvivalDRTMLE`` runs another estimator under an empty guard, so it names the engine of
    # the fit itself.
    engine = (
        estimator._key_engine(data)
        if hasattr(estimator, "_key_engine")
        else getattr(estimator, "_support_engine", None) or (str(estimator._estimator),)
    )
    ratio = _resolved_ratio(estimator, data)
    # As on the point key (X121, X129): the interval of the density route reads the fitted
    # density ratio at each dose node. In sample it needs a Donsker density learner. Out of fold
    # the key reads whether the density is known or learned, and the bin setting.
    density_route = (
        ratio == "density"
        and engine in (("tmle",), ("sdr",))
        and any(kind in ("continuous", "mixed") for kind in levels)
    )
    density_family: tuple[tuple[str, Any], ...] = (
        (
            ("density_learner", density_learner_kind(estimator.treatment_learner)),
            ("density_bins", density_bins_reading(estimator)),
        )
        if density_route and cross_fitted
        else (("density_learner_family", density_learner_family(estimator.treatment_learner)),)
        if density_route
        else ()
    )
    key = SupportKey(
        kind="longitudinal",
        engine=engine,
        family=frozenset(
            (
                outcome_kind,
                "msm" if has_msm else "regimens",
                *regimen_kinds,
            )
        ),
        outcome=_outcome(data, estimator.q_bounds),
        # An eliminated competing event is censoring with a second factor of its own, which
        # no study of censoring alone covers.
        missing=(
            ("censoring", "eliminated")
            if getattr(data, "eliminated", ())
            else ("censoring",)
            if data.has_censoring
            else ("complete",)
        ),
        treatment=("held", *levels) if data.treatment_held else levels,
        weighting=_weighting(data),
        splitting=(
            ("cross_fitted", "repeated")
            if cross_fitted and repeats > 1
            else ("cross_fitted",)
            if cross_fitted
            else ("in_sample",)
        ),
        dependence="",
        qualifiers=frozenset(
            (
                *known_nodes,
                *(
                    (NO_FOLD_COVARIANCE,)
                    if "learned" in regimen_kinds
                    and _declines_fold_covariance(estimator, "longitudinal")
                    else ()
                ),
                # A drift-corrected fit that declares some censoring factors and not all.
                *(estimator._key_qualifiers(data) if hasattr(estimator, "_key_qualifiers") else ()),
                *(
                    (f"separable_first_cause_{separable_first}",)
                    if separable_first is not None
                    else ()
                ),
                # A declared node read in the weighted sample is an estimated factor of its own
                # construction (``mechanism_law="sample"``), as on the point key.
                *(("tilted_mechanism",) if tilts_node_declarations(data) else ()),
                # Karim's (C2) balance is not met as stated, so no replicate row covers the fit
                # (X2), as on the point key.
                *(("unbalanced_psu_folds",) if unbalanced_psu_folds(estimator, data) else ()),
            )
        ),
        options=(
            ("normalization", _option(estimator._normalization())),
            ("ratio", _option(ratio)),
            *density_family,
            ("survival_model", _option(estimator.survival_model)),
            ("targeting", _option(estimator.targeting)),
            ("isotonic", _option(estimator.isotonic)),
            ("node_bounds", bool(getattr(estimator, "node_bounds", None))),
            ("hazard_pooling", _option(getattr(estimator, "hazard_pooling", "node"))),
            ("ratio_trim", getattr(estimator, "ratio_trim", None) is not None),
            ("markov_order", getattr(data, "markov_order", None) is not None),
            # A node with declared atoms reads its law as atoms and a continuous part, and a
            # policy can move mass between atoms, whether or not that node's cap is tuned, so
            # only a row of a study at atoms covers it (X75).
            ("dose_atoms", declares_dose_atoms(data)),
            ("tuned_cap", tuned_cap),
            ("tuned_atoms", tuned_atoms),
            ("fitted_policy", fitted_policy),
            *_stopping_options(estimator).items(),
            # A hazard fit with a covariate block at a node after the first runs the backward
            # pass (X70 parts (b1) and (b2)), a different estimator from the baseline hazard
            # engine.
            (
                "later_covariates",
                estimator.survival_model == "hazard"
                and any(getattr(data, "time_varying_names", ())[1:]),
            ),
            # The delete-one-cluster jackknife (X54 (c)). No registered row lists it, so the
            # fit reads experimental until its study registers.
            *(
                (("cluster_variance", "jackknife"),)
                if getattr(estimator, "cluster_variance", "influence_curve") == "jackknife"
                else ()
            ),
            # A replicate design replaces the variance of every estimate (X2): its type and
            # route are what a replicate row measured, as on the point key.
            *(
                (
                    ("replicate_type", data.replicates.type),
                    (
                        "replicate_variance",
                        getattr(estimator, "replicate_variance", "linearized"),
                    ),
                )
                if getattr(data, "replicates", None) is not None
                else ()
            ),
            # The Deep LTMLE joint construction (X94 part (c)): one network per fold supplies
            # the initial fit and the mechanism. The value names the path, not the learner class.
            *(
                (("joint_learner", "deep_ltmle"),)
                if getattr(estimator, "joint_learner", None) is not None
                else ()
            ),
            # The stacked initial (X94 plan D): the network's sequential means combined with a
            # recursion's on held-out risk. The value names the construction; the network's
            # settings (``td_lambda``, ``n_networks``) and the recursion's library stay out.
            *(
                (("joint_initial", "stack"),)
                if getattr(estimator, "joint_learner", None) is not None
                and getattr(estimator, "joint_initial", "network") == "stack"
                else ()
            ),
            # A Riesz regimen fit keyed on the ``riesz_tmle`` engine names its representer,
            # submodel, dictionary and tuning, as a point fit does, and its fluctuation link,
            # so a row of one configuration never covers another (R1 plan 6.4). The analytic
            # weighted twin keys the shipped ``tmle`` engine and carries none of them.
            *(
                (
                    *riesz_options(**estimator.support_options(data)).items(),
                    ("fluctuation", estimator.fluctuation),
                )
                if engine == ("riesz_tmle",)
                else ()
            ),
            # A number for the logistic outcome bound changes every targeting solve, and no
            # study row was measured at one. The estimators without a fluctuation ignore it.
            *(
                (("submodel_alpha", _submodel_alpha(estimator.alpha)),)
                if getattr(estimator, "_estimator", "tmle") == "tmle"
                and getattr(estimator, "alpha", "auto") != "auto"
                and getattr(estimator, "fluctuation", "logistic") == "logistic"
                else ()
            ),
        ),
    )
    key = _with_dependence(key, data)
    # X54 part (h), as for a point fit.
    # The learners are chosen by column name; the key holds node positions.
    # X157-F3, F10: a tilt reads its row only inside the range the row's study measured, and
    # X310: a cross-fitted fit only at the fold count its row's study measured.
    ranges = (
        *split_options(outer_folds, repeats=repeats).items(),
        *((("tilt_ratio", float(tilt_ratio)),) if tilt_ratio is not None else ()),
        *((("rr_delta", tuple(float(d) for d in rr_delta)),) if rr_delta is not None else ()),
    )
    if ranges:
        key = replace(key, options=key.options + ranges)
    adaptive = _adaptive_qualifiers(
        key, _longitudinal_nuisance_learners(estimator, data, known_factors)
    )
    key = replace(key, qualifiers=key.qualifiers | adaptive)
    joint = getattr(estimator, "joint_learner", None)
    learners = {
        "outcome": _learner_type(estimator.outcome_learner if joint is None else joint),
        "pseudo": _learner_type(estimator.pseudo_learner if joint is None else joint),
        "treatment": _learner_type(
            joint
            if joint is not None and estimator.treatment_learner is None
            else estimator.treatment_learner
        ),
        "censoring": _learner_type(
            joint
            if joint is not None and estimator.censoring_learner is None
            else estimator.censoring_learner
        ),
    }
    if joint is not None and getattr(estimator, "joint_initial", "network") == "stack":
        learners["stacked_outcome"] = _learner_type(estimator.outcome_learner)
        learners["stacked_pseudo"] = _learner_type(
            estimator.outcome_learner
            if estimator.pseudo_learner is None
            else estimator.pseudo_learner
        )
    if getattr(data, "eliminated", ()):
        # The censoring learner fits the prevented cause unless a competing learner is set.
        competing = estimator.competing_learner
        learners["competing"] = (
            learners["censoring"] if competing is None else _learner_type(competing)
        )
    return key, learners


def structural_key(
    estimator: Any,
    data: Any,
    *,
    cross_fitted: bool,
    has_regimens: bool,
    covariate_features: bool,
    outer_folds: int,
    distinct_splits: int,
    combined_splits: int,
    split_source: str,
) -> tuple[SupportKey, dict[str, type | None]]:
    """The key and the learner classes of a structural nested mean fit.

    The key reads the axes of a longitudinal key. The engine is ``("snmm",)``, and the family
    holds the outcome kind ``end_of_study``, the flag ``blips`` and, with a declared regimen,
    the flags ``regimens`` and ``static``. The estimator refuses censoring, a held decision, a
    declared mechanism and a working model before it classifies, so the missing and qualifier
    axes are fixed.

    A cross-fitted fit of more than one distinct split reads the splitting
    ``("cross_fitted", "repeated")`` and four more options (X165-F10b): ``split_source``,
    ``outer_folds``, ``repeats`` (the splits the median combines; a row covers at least its
    count and an odd count only) and ``units`` (the unit count; a row covers at least its
    count). Eleven copies of one split are that split, so a fit whose splits are one partition
    reads a single split. A single-split key holds its fold count alone, as
    ``single_split_folds``, and an in-sample key holds none of them.

    ``repeats`` counts the splits the median combines. At two to four folds they are all
    distinct (:meth:`~cleverly.longitudinal.StructuralNestedMean.fit` redraws or refuses a
    repeat). At five folds or more a repeat the data cannot avoid is kept and counted, so a row
    that covers a repeated key of five folds or more would need the distinct count as well.

    Parameters
    ----------
    estimator : StructuralNestedMean
        The estimator. It is read and never modified.
    data : LongitudinalData
        The prepared panel.
    cross_fitted : bool
        Whether the outer split holds more than one fold.
    has_regimens : bool
        Whether the fit declares static regimens.
    covariate_features : bool
        Whether a blip feature reads a time-varying covariate.
    outer_folds : int
        The fewest realized folds of the fit's splits.
    distinct_splits : int
        How many distinct partitions the fit's splits hold, whatever their fold labels.
    combined_splits : int
        How many splits the median rule combines.
    split_source : {"drawn", "frozen"}
        ``"frozen"`` for splits supplied as ``frozen_folds``, ``"drawn"`` for splits the fit
        drew from seeds.

    Returns
    -------
    tuple of SupportKey and dict
        The key, and the learner class per nuisance role (``None`` for a default learner).
    """
    repeated = cross_fitted and distinct_splits > 1
    options: tuple[tuple[str, Any], ...] = (("covariate_features", bool(covariate_features)),)
    if repeated:
        options += ((SPLIT_SOURCE, str(split_source)), (UNITS, int(data.n)))
    if cross_fitted:
        options += tuple(
            split_options(outer_folds, repeats=combined_splits if repeated else 1).items()
        )
    levels = tuple(
        kind if kind != "categorical" else str(len(node))
        for kind, node in (
            (data.node_kind(time), node) for time, node in enumerate(data.treatment_levels, 1)
        )
    )
    key = SupportKey(
        kind="longitudinal",
        engine=("snmm",),
        family=frozenset(
            ("end_of_study", "blips", *(("regimens", "static") if has_regimens else ()))
        ),
        outcome=_outcome(data, None),
        missing=("complete",),
        treatment=levels,
        weighting=_weighting(data),
        splitting=(
            ("cross_fitted", "repeated")
            if repeated
            else ("cross_fitted",)
            if cross_fitted
            else ("in_sample",)
        ),
        dependence="",
        qualifiers=frozenset(),
        options=options,
    )
    key = _with_dependence(key, data)
    learners = {
        "outcome": _learner_type(estimator.outcome_learner),
        "treatment": _learner_type(estimator.treatment_learner),
        "regression": _learner_type(estimator.regression_learner),
    }
    return key, learners


def blip_key(
    estimator: Any,
    data: Any,
    *,
    outer_folds: int,
    nodes: tuple[int, ...],
    covariate_features: bool,
    pre_node_censoring: bool,
) -> tuple[SupportKey, dict[str, type | None]]:
    """The key and the learner classes of a blip projection fit.

    The key reads the axes of a longitudinal key. The engine is ``("blip_tmle",)``, and the
    family holds the outcome kind and the flag ``blip_projection``. The options hold the
    declared nodes, whether a feature reads a time-varying covariate, and whether a unit is
    censored before a declared node: that selects the pre-node targeting stage, a different
    estimator of the projection's moments, which ``missing`` does not say.

    Parameters
    ----------
    estimator : BlipProjection
        The estimator. It is read and never modified.
    data : LongitudinalData
        The prepared panel.
    outer_folds : int
        The realized folds of the fit's split, ``1`` for an in-sample fit.
    nodes : tuple of int
        The declared nodes, counted from one.
    covariate_features : bool
        Whether a feature reads a time-varying covariate.
    pre_node_censoring : bool
        Whether a unit is censored before a declared node.

    Returns
    -------
    tuple of SupportKey and dict
        The key, and the learner class per nuisance role (``None`` for a default learner).
    """
    from .longitudinal.estimator import _known_nodes, outcome_kind

    levels = tuple(
        kind if kind != "categorical" else str(len(node))
        for kind, node in (
            (data.node_kind(time), node) for time, node in enumerate(data.treatment_levels, 1)
        )
    )
    key = SupportKey(
        kind="longitudinal",
        engine=("blip_tmle",),
        family=frozenset((outcome_kind(data), "blip_projection")),
        outcome=_outcome(data, estimator.q_bounds),
        missing=(
            ("censoring", "eliminated")
            if getattr(data, "eliminated", ())
            else ("censoring",)
            if data.has_censoring
            else ("complete",)
        ),
        treatment=levels,
        weighting=_weighting(data),
        splitting=("cross_fitted",) if outer_folds > 1 else ("in_sample",),
        dependence="",
        qualifiers=frozenset(_known_nodes(data)),
        options=(
            ("nodes", tuple(int(node) for node in nodes)),
            ("covariate_features", bool(covariate_features)),
            ("pre_node_censoring", bool(pre_node_censoring)),
            ("markov_order", getattr(data, "markov_order", None) is not None),
            # Only a declared number is keyed: "auto" is the default the studies cover.
            *(
                (("submodel_alpha", _submodel_alpha(estimator.alpha)),)
                if estimator.alpha != "auto"
                else ()
            ),
            *split_options(outer_folds).items(),
        ),
    )
    key = _with_dependence(key, data)
    learners = {
        "outcome": _learner_type(estimator.outcome_learner),
        "pseudo": _learner_type(estimator.pseudo_learner),
        "treatment": _learner_type(estimator.treatment_learner),
        "censoring": _learner_type(estimator.censoring_learner),
    }
    return key, learners


# ---------------------------------------------------------------------- the targets

#: What a plan assigns through a visit: one word for its nodes when they agree, else one word
#: per node (:func:`~cleverly.longitudinal._target_descriptors.plan_descriptors`).
Descriptor = str | tuple[str, ...]

#: What a target compares: one regimen's level, the difference of two, or a ratio of two.
TargetStatistic = Literal["level", "difference", "risk_ratio", "survival_ratio", "odds_ratio"]

#: The interval a target was scored with, or that an estimate shows: ``"point"`` for a study
#: or an estimate without one. ``"policy"`` is the interval of ``variance="policy_weighted"``,
#: which reports another variance than the default Wald interval.
TargetInterval = Literal["wald", "policy", "percentile", "bca", "point"]


@dataclass(frozen=True)
class Target:
    """What one estimate estimates, in the terms a support row declares.

    Parameters
    ----------
    statistic : str
        A member of :data:`TargetStatistic`.
    regimens : tuple of str or tuple of str
        The descriptor of each regimen it reads through :attr:`visit`, the reference last. On a
        point fit, the code of each arm (:func:`arm_targets`).
    visit : int or None
        The node index, counted from one, or ``None`` on a point fit.
    cause : int, default 0
        The position of the cause in the data's cause order, 0 on a fit with one outcome.
    """

    statistic: TargetStatistic
    regimens: tuple[Descriptor, ...]
    visit: int | None
    cause: int = 0


@dataclass(frozen=True)
class MeasuredTarget:
    """Targets a gated, passing check of a row's study scored on a fit that reaches the row.

    Parameters
    ----------
    statistic : str
        A member of :data:`TargetStatistic`.
    regimens : tuple of str or tuple of str
        The descriptor of the regimen of a level, or of the two of a difference or a ratio.
    visits : tuple of int or None
        The first and the last visit scored. A visit between them counts as measured, by
        interpolation. A visit outside them does not. ``None`` for a point fit, which has no
        visits, and it matches no longitudinal estimate.
    causes : tuple of int, default (0,)
        The positions of the causes scored, in the data's cause order.
    interval : {"wald", "policy", "percentile", "bca", "point"}, default "wald"
        The interval the check scored, ``"point"`` when it scored the estimate alone.

    Raises
    ------
    ValueError
        When the regimens do not fit the statistic, the visits are not an increasing pair, or a
        mixed plan, whose descriptor changes with the visit, spans two visits.

    Examples
    --------
    >>> from cleverly._support import MeasuredTarget, Target
    >>> measured = MeasuredTarget("difference", ("1", "0"), (5, 5))
    >>> measured.covers(Target("difference", ("0", "1"), 5), "wald")
    True
    >>> measured.covers(Target("level", ("1",), 5), "wald")
    False
    """

    statistic: TargetStatistic
    regimens: tuple[Descriptor, ...]
    visits: tuple[int, int] | None
    causes: tuple[int, ...] = (0,)
    interval: TargetInterval = "wald"

    def __post_init__(self) -> None:
        if len(self.regimens) != (1 if self.statistic == "level" else 2):
            raise ValueError(f"a {self.statistic} target got regimens {self.regimens!r}")
        if self.visits is None:
            return
        first, last = self.visits
        if not 1 <= first <= last:
            raise ValueError(f"visits= is the first and the last visit scored; got {self.visits}")
        if first != last and any(isinstance(regimen, tuple) for regimen in self.regimens):
            raise ValueError("a mixed plan is declared one visit at a time")

    def covers(self, target: Target, interval: TargetInterval) -> bool:
        """Whether ``target`` was measured for an estimate that shows ``interval``.

        Parameters
        ----------
        target : Target
            The target of the estimate.
        interval : {"wald", "policy", "percentile", "bca", "point"}
            The interval it shows. An estimate that shows none is covered by a check of any
            interval, since each scored the same estimate.

        Returns
        -------
        bool
            ``True`` when the statistic, the regimens, the cause and the visit all match. A
            comparison may be reversed: that flips the sign of a difference, or of a log ratio,
            and of its curve, and mirrors its interval.
        """
        if self.visits is None or target.visit is None:
            same_visit = self.visits is None and target.visit is None
        else:
            same_visit = self.visits[0] <= target.visit <= self.visits[1]
        return (
            target.statistic == self.statistic
            and target.regimens in (self.regimens, self.regimens[::-1])
            and target.cause in self.causes
            and same_visit
            and interval in ("point", self.interval)
        )


@dataclass(frozen=True)
class ArmTargets:
    """What a point fit's arm-indexed estimates estimate, and how the user names the arms.

    Parameters
    ----------
    targets : mapping of str to Target
        The target of each arm-indexed name the fit can report.
    labels : mapping of str to str
        The user's label of each arm code.
    """

    targets: Mapping[str, Target]
    labels: Mapping[str, str]


def arm_targets(data: Any, reference_arm: float) -> ArmTargets:
    """The targets of the arm-indexed names a point fit can report.

    Each name is built forward from the arm codes, as the targets build it
    (:func:`~cleverly.targets.base.arm_alias`), and never parsed. The names are the mean under
    each arm, and the difference, the risk ratio and the odds ratio of each arm against the
    reference. Another name, such as ``"att"`` or a stratum's, is absent, so no row can count
    it as measured.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    reference_arm : float
        The code of the arm every contrast is taken against.

    Returns
    -------
    ArmTargets
        The targets by reported name, each arm described by its integer code, and the labels.
        Both are empty for a continuous treatment, which has no arms.
    """
    from .targets.base import arm_alias, parameter_name

    if data.is_continuous_treatment:
        return ArmTargets({}, {})
    labels = {str(int(code)): data.arm_label(code) for code in data.arm_codes}
    collapse = data.is_binary_treatment
    targets = {
        parameter_name("ey", arm=label): Target("level", (code,), None)
        for code, label in labels.items()
    }
    if collapse:
        # A two-armed fit also names its levels by arm code.
        targets |= {f"ey{code}": Target("level", (code,), None) for code in labels}
    reference = str(int(reference_arm))
    statistics: dict[str, TargetStatistic] = {
        "ate": "difference",
        "rr": "risk_ratio",
        "or": "odds_ratio",
    }
    for stem, statistic in statistics.items():
        for code, label in labels.items():
            if code != reference:
                name = arm_alias(stem, arm=label, versus=labels[reference], collapse=collapse)
                targets[name] = Target(statistic, (code, reference), None)
    return ArmTargets(targets, {code: str(label) for code, label in labels.items()})


# ------------------------------------------------------------------ rows and classify


@dataclass(frozen=True)
class SupportRow:
    """One configuration a registered study covers.

    Parameters
    ----------
    id : str
        The row id.
    key : SupportKey
        The configuration, as one explicit key.
    kinds : frozenset of str
        What the row licenses: members of :data:`Kind`.
    evidence : tuple of str
        Registered study slugs.
    cells : tuple of str
        The licensing cells or truth rows.
    stacked_score_learners : mapping of str to type or None, default None
        The exact learner class per nuisance role of a row whose estimator stacks that
        learner's score, so its interval needs the class itself (the parametric g-formula's
        ``GLM``). A ``None`` class requires that the fit sets no learner for the role. No row
        names a learner to certify it (X129).
    limits : tuple of str, default ()
        The stated limits of the row.
    shortfalls : tuple of tuple of str, default ()
        Pairs of a kind and a sentence. The sentence states the measured number of a red
        cell inside the configuration of the row. A fit that reads the kind from this row is
        experimental, and the sentence is a reason of its label. A ``band`` shortfall states a
        reading of the default band: a band built with another triple that the row lists in
        ``band_options``, which its own cells measured, does not read it.
    kind_families : tuple of tuple, default ()
        Pairs of a kind and the target families that kind covers. A kind with no pair covers
        every family of the row. A fit that holds a family outside the pair reads the kind as
        unlicensed.
    wald_estimands : frozenset of str or None, default None
        The names whose intervals a case-control row measured, for every kind of interval. An
        unnamed estimate reads experimental there. ``None`` on every other row.
    band_options : tuple of tuple of str, default (("mammen", "logit", "normal"),)
        The ``(multiplier_kind, band_scale, band_reference)`` triples the row's band cells
        measured. A band built with another triple is experimental, and the fit's other
        estimates keep the row. The field means nothing on a row that does not license
        ``band``.
    band_option_shortfalls : tuple of tuple, default ()
        Pairs of a band option and a sentence. The sentence states the measured number of a red
        band cell for that option alone. A band built with that option is experimental, and the
        sentence is a reason of its label.
    band_option_draws : tuple of tuple, default ()
        Pairs of a band option and the multiplier draws its cell measured. A band built with
        that option and fewer draws is experimental. An option with no pair reads any count.
    band_requirement : tuple of frozenset of str and float or None, default None
        The exact member names and alpha required by a joint coverage cell. This can
        restrict band support only, independently of each member's own evidence.
    targets : tuple of MeasuredTarget or None, default None
        The targets the row's studies measured. An estimate of any other target is
        experimental (:func:`support_for` on a point row, :func:`qualify_target` on a
        longitudinal one). ``()`` says that they measured none of the levels, differences and
        ratios, and ``None`` that the row does not declare its targets, so none is checked.
    measured_bands : tuple of frozenset of Target, default ()
        The sets of targets whose joint coverage a gated band cell passed, for a band that
        holds a target the row did not measure alone. :func:`band_support` reads the members of
        a band over exactly such a set from before the target check. The set says nothing
        about one member.
    derivative_target : str or None, default None
        The design whose measured difference restricts both point and interval support.
    """

    id: str
    key: SupportKey
    kinds: frozenset[str]
    evidence: tuple[str, ...]
    cells: tuple[str, ...] = ()
    stacked_score_learners: Mapping[str, type | None] | None = None
    limits: tuple[str, ...] = ()
    shortfalls: tuple[tuple[str, str], ...] = ()
    kind_families: tuple[tuple[str, frozenset[str]], ...] = ()
    band_options: tuple[BandOption, ...] = (DEFAULT_BAND_OPTION,)
    band_option_shortfalls: tuple[tuple[BandOption, str], ...] = ()
    band_option_draws: tuple[tuple[BandOption, int], ...] = ()
    band_requirement: tuple[frozenset[str], float] | None = None
    targets: tuple[MeasuredTarget, ...] | None = None
    measured_bands: tuple[frozenset[Target], ...] = ()
    derivative_target: Literal["binary", "multi_arm"] | None = None
    wald_estimands: frozenset[str] | None = None

    def _case_control_shortfall(self, estimand: str | None) -> str | None:
        """Why a case-control target lacks evidence within a family the row covers."""
        if self.key.weighting != "case_control":
            return None
        if self.wald_estimands is not None and estimand in self.wald_estimands:
            return None
        missing = "the odds ratio interval" if estimand == "or" else "this contrast"
        return (
            "The case-control study measured intervals for the arm means, ATE and risk ratio "
            f"only. It did not measure {missing}."
        )

    def licenses(self, kind: str, families: frozenset[str]) -> bool:
        """Whether the row licenses ``kind`` for a fit that holds ``families``.

        Parameters
        ----------
        kind : str
            A member of :data:`Kind`.
        families : frozenset of str
            The target families of the fit.

        Returns
        -------
        bool
            ``True`` when the row lists the kind and the kind covers every family of the fit.
        """
        if kind not in self.kinds:
            return False
        covered = dict(self.kind_families).get(kind)
        return covered is None or families <= covered

    def matches(self, key: SupportKey, learners: Mapping[str, type | None]) -> bool:
        """Whether a fit with ``key`` and ``learners`` falls inside this row.

        Parameters
        ----------
        key : SupportKey
            The key of the fit.
        learners : mapping of str to type or None
            The learner class per nuisance role. A role the row names compares with ``is``.

        Returns
        -------
        bool
            ``True`` when the row covers the key and every learner the row names is the fit's.
        """
        if not key.is_covered_by(self.key):
            return False
        return all(
            learners.get(role) is cls for role, cls in (self.stacked_score_learners or {}).items()
        )


# ------------------------------------------------------------------ the Riesz options

#: The values each option of a ``riesz_tmle`` key can take. ``representer`` names the strategy,
#: ``submodel`` the fluctuation, ``dictionary`` the direct dictionary declaration
#: (``"none"`` off the direct route, ``"declared_sieve"`` for a scheduled user sieve)
#: and ``tuning`` its penalty tuning (direct keys only; ``"user"`` for a theorem tuning
#: with ``penalty``, ``c2`` or ``inner_folds`` set away from the studied defaults).
#: ``policy_form`` sits only on point MTP keys of a direct representer (:func:`riesz_options`).
RIESZ_OPTION_VALUES: Final[Mapping[str, tuple[str, ...]]] = {
    "representer": ("analytic", "direct", "provided", "custom"),
    "submodel": ("covariate", "weighted"),
    "dictionary": ("sieve", "declared_sieve", "saturated", "fixed", "none"),
    "tuning": ("theorem", "appendix", "user"),
    "policy_form": ("single_covering_piece", "other"),
}

#: Why a direct representer of an uncapped ``Shift`` or ``Scale`` is experimental.
POLICY_UNBOUNDED_REASON: Final[str] = (
    "the ratio is not shown bounded (Remark 2 (i), CNS Assumption 9): no bounded support is "
    "mapped into itself"
)

#: Why a direct representer of a capped or piecewise map is experimental.
POLICY_BREAKPOINT_REASON: Final[str] = (
    "the ratio can jump at a cap or a breakpoint, outside the approximation-rate condition"
)

#: Why a direct representer of a map whose image of the support is unknown is experimental.
POLICY_UNCHECKED_REASON: Final[str] = (
    "the policy's map of the support cannot be checked, so the ratio bound is not established"
)


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and bool(math.isfinite(value))
    )


def _policy_form_reason(policy: Any, support: Any) -> str | None:
    """Why one policy is not a single covering piece, or ``None`` when it is."""
    from .interventions.policy import ModifiedPolicy, Piecewise, Scale, Shift

    if isinstance(policy, (Shift, Scale)):
        return POLICY_UNBOUNDED_REASON if policy.cap is None else POLICY_BREAKPOINT_REASON
    if isinstance(policy, Piecewise):
        return POLICY_BREAKPOINT_REASON
    if (
        not isinstance(policy, ModifiedPolicy)
        or policy.randomizer is not None
        or not isinstance(policy.pieces, tuple)
    ):
        return POLICY_UNCHECKED_REASON
    if len(policy.pieces) != 1:
        return POLICY_BREAKPOINT_REASON
    (piece,) = policy.pieces
    if piece.is_identity or piece.to_atom is not None:
        return POLICY_BREAKPOINT_REASON
    if support is None or not (_finite_number(support.lower) and _finite_number(support.upper)):
        return POLICY_UNCHECKED_REASON
    if callable(piece.lower) or callable(piece.upper):
        return POLICY_UNCHECKED_REASON
    if piece.lower > support.lower or piece.upper < support.upper:
        return POLICY_UNCHECKED_REASON
    return None


def riesz_policy_form(
    policies: Sequence[Any], support: Any
) -> tuple[Literal["single_covering_piece", "other"], tuple[str, ...]]:
    """The ``policy_form`` of a point MTP fit with a direct representer, and why.

    The form is ``"single_covering_piece"`` when every policy is a ``ModifiedPolicy`` of one
    ``Piece`` with no randomizer, the piece is not an identity piece and has no ``to_atom``, a
    ``Support`` with finite numeric bounds is declared, and the piece's bounds are numbers (not
    callables) that cover it.
    That is the form whose density ratio Remark 2 (i) and CNS Assumption 9 can bound, given the
    declared smoothness of the map (Díaz et al. 2023, Assumption 4), which no object can show.

    Parameters
    ----------
    policies : sequence of policy
        The declared policies.
    support : Support or None
        The data's declared ``treatment_support=``.

    Returns
    -------
    tuple of str and tuple of str
        The form, and the distinct reasons, in first-seen order, that make it ``"other"``.
    """
    reasons = _unique(
        reason
        for reason in (_policy_form_reason(policy, support) for policy in policies)
        if reason is not None
    )
    return ("other" if reasons else "single_covering_piece"), reasons


def riesz_options(
    *,
    representer: str,
    submodel: str,
    dictionary: str = "none",
    tuning: str | None = None,
    policy_form: str | None = None,
) -> dict[str, str]:
    """The options of a ``riesz_tmle`` support key.

    Parameters
    ----------
    representer : {"analytic", "direct", "provided", "custom"}
        The representer strategy; ``"custom"`` for a custom nested functional.
    submodel : {"covariate", "weighted"}
        The fluctuation submodel.
    dictionary : str, default "none"
        The dictionary kind of a direct representer, and ``"none"`` for every other one.
    tuning : {"theorem", "appendix", "user"} or None, default None
        The penalty tuning of a direct representer, and ``None`` for every other one.
    policy_form : {"single_covering_piece", "other"} or None, default None
        The :func:`riesz_policy_form` of a point MTP fit with a direct representer, and
        ``None`` for every other fit. A shipped TMLE key and an analytic Riesz key never carry
        it, so a row that covers them keeps covering them (:meth:`SupportKey.differing_axes`).

    Returns
    -------
    dict of str to str
        The option names and values.

    Raises
    ------
    ValueError
        When a value is outside :data:`RIESZ_OPTION_VALUES`, or an option is given or missing
        against the representer.
    """
    direct = representer == "direct"
    if direct != (dictionary != "none") or direct != (tuning is not None):
        raise ValueError(
            "a direct representer's key names its dictionary kind and tuning, and no other "
            f"key does; got representer={representer!r}, dictionary={dictionary!r}, "
            f"tuning={tuning!r}"
        )
    if policy_form is not None and not direct:
        raise ValueError("only a direct representer's point MTP key names its policy_form")
    options = {"representer": representer, "submodel": submodel, "dictionary": dictionary}
    if tuning is not None:
        options["tuning"] = tuning
    if policy_form is not None:
        options["policy_form"] = policy_form
    for name, value in options.items():
        if value not in RIESZ_OPTION_VALUES[name]:
            raise ValueError(
                f"riesz_tmle option {name}={value!r} is not one of {RIESZ_OPTION_VALUES[name]}"
            )
    return options


def registered_rows() -> tuple[SupportRow, ...]:
    """The registered support rows.

    Returns
    -------
    tuple of SupportRow
        The point-treatment and longitudinal rows of :mod:`cleverly._support_rows`.
    """
    from ._support_rows import LONGITUDINAL_ROWS, POINT_ROWS

    return (*POINT_ROWS, *LONGITUDINAL_ROWS)


#: The module's own :func:`registered_rows`, against which a replaced one is detected.
_REGISTERED_ROWS: Final = registered_rows


@dataclass(frozen=True)
class Classification:
    """The outcome of matching one fit against the rows.

    Parameters
    ----------
    key : SupportKey
        The key of the fit.
    learners : mapping of str to type or None
        The learner class per nuisance role.
    row : SupportRow or None
        The matching row, or ``None``.
    nearest : tuple of str and tuple of str, or None
        With no match, the id of the row that differs on the fewest axes and the names of those
        axes. ``None`` when there are no rows.
    conditions : tuple of Refusal
        The group-A conditions the fit meets. Each one makes the fit experimental.
    arms : ArmTargets or None, default None
        What the arm-indexed names of a point fit estimate, when the matched row declares its
        targets, else ``None``. A declaring point row reads every estimate as unmeasured
        without it.
    density_gaps : tuple of str
        Failures of density or policy provenance, rebuilt separately from saved conditions.
    t21_targets : frozenset of str or None
        At 20 core bins, names of contrasts with property evidence. Otherwise ``None``.
    derivative_estimands : frozenset of str, default empty
        Native differences measured by the derivative study, resolved after the key lookup.
    design_width : DesignWidth or None
        The width of an in-sample point fit's outcome regression, or ``None`` for a fit with none
        to read. A width past its limit makes the fit experimental, and
        :func:`~cleverly._design_width.design_width_reason` words it for each kind of interval.
    arm_aliases : mapping of str to str
        The labelled arm means of a binary case-control fit and their short names.
    enough_events : frozenset of str, default empty
        The estimates whose own solves have enough events, beside a few-events condition that
        another estimate of the fit raised.  :func:`for_estimate` drops the condition for them.
        An estimate that is not named keeps it.
    flexible_estimated : str or False, default False
        The notice for flexible reductions with estimated probabilities, when applicable.
    """

    key: SupportKey
    learners: Mapping[str, type | None] = field(default_factory=dict)
    row: SupportRow | None = None
    nearest: tuple[str, tuple[str, ...]] | None = None
    conditions: tuple[Refusal, ...] = ()
    arms: ArmTargets | None = None
    density_gaps: tuple[str, ...] = ()
    t21_targets: frozenset[str] | None = None
    derivative_estimands: frozenset[str] = frozenset()
    design_width: DesignWidth | None = None
    arm_aliases: Mapping[str, str] = field(default_factory=dict)
    enough_events: frozenset[str] = frozenset()
    flexible_estimated: str | Literal[False] = False

    @property
    def label(self) -> SupportLabel:
        """``"supported"`` for a matched row with no condition, no gap and a width inside."""
        if self.flexible_estimated or self.density_gaps or self.t21_targets == frozenset():
            return "experimental"
        wide = self.design_width is not None and self.design_width.past
        return (
            "supported"
            if self.row is not None and not self.conditions and not wide
            else "experimental"
        )


def _compare_submodel_alpha(key: SupportKey) -> bool:
    """Whether to mention a logistic bound when explaining a nearest row."""
    options = dict(key.options)
    # A live EP learner can key a bound even when the update is linear.
    return "submodel_alpha" in options or (
        key.kind == "point"
        and key.engine != ("adaptive_iptw",)
        and options.get("fluctuation") == "logistic"
    )


#: Classifications of the registered rows already computed, by key, learners and conditions.
#: Each entry also holds the row tables and matching functions it was computed from, so a
#: replaced one misses.
_CLASSIFIED: dict[tuple[Any, ...], tuple[tuple[Any, ...], Classification]] = {}
#: Entries kept before the cache is emptied.
_CLASSIFIED_SIZE: Final[int] = 512


def _registered_tables() -> tuple[Any, ...] | None:
    """What a classification of the registered rows is computed from, or ``None``.

    ``None`` when :func:`registered_rows` is replaced. Otherwise the two row tables and the
    matching functions, each by identity, so an entry computed before any of them was replaced
    (a mutation test patches :func:`option_covered`) is never read after.
    """
    if globals()["registered_rows"] is not _REGISTERED_ROWS:
        return None
    from . import _support_rows

    return (
        _support_rows.POINT_ROWS,
        _support_rows.LONGITUDINAL_ROWS,
        globals()["option_covered"],
        globals()["options_covered"],
        SupportRow.matches,
        SupportKey.differing_axes,
        SupportKey.is_covered_by,
        SupportKey.axes,
    )


def classify_key(
    key: SupportKey,
    learners: Mapping[str, type | None],
    conditions: Sequence[Refusal] = (),
    *,
    rows: Sequence[SupportRow] | None = None,
) -> Classification:
    """Match a key against the rows. It never raises for an unmatched key.

    A key matched against the registered rows is matched once per process: a repeated fit of
    the same configuration reads the stored classification, which is equal to a fresh one.

    Parameters
    ----------
    key : SupportKey
        The key of the fit.
    learners : mapping of str to type or None
        The learner class per nuisance role.
    conditions : sequence of Refusal, default ()
        The group-A conditions the fit meets.
    rows : sequence of SupportRow or None, default None
        The rows to match. ``None`` reads :func:`registered_rows`.

    Returns
    -------
    Classification
        The matching row, or the nearest row and its differing axes.

    Raises
    ------
    RuntimeError
        When two rows match. The row tests make this unreachable.
    """
    tables = _registered_tables() if rows is None else None
    if tables is None:
        return _classify(key, learners, conditions, rows)
    try:
        entry = (key, repr(key), tuple(sorted(learners.items())), tuple(conditions))
        stored = _CLASSIFIED.get(entry)
    except TypeError:
        return _classify(key, learners, conditions, rows)
    if stored is not None and all(a is b for a, b in zip(stored[0], tables, strict=True)):
        return replace(stored[1], key=key, learners=learners)
    classification = _classify(key, learners, conditions, rows)
    if len(_CLASSIFIED) >= _CLASSIFIED_SIZE:
        _CLASSIFIED.clear()
    _CLASSIFIED[entry] = (tables, classification)
    return classification


def _only_splits_differ(key: SupportKey, row_key: SupportKey) -> bool:
    """Whether the options ``row_key`` does not cover all describe the splits, and some does.

    ``False`` when the splitting itself differs, because the split options follow from it.
    """
    if key.splitting != row_key.splitting:
        return False
    mine, theirs = dict(key.options), dict(row_key.options)
    differing = {
        name
        for name in mine.keys() | theirs.keys()
        if not (name in mine and name in theirs and option_covered(name, mine[name], theirs[name]))
        and not (name in _ROW_ONLY_RANGE_OPTIONS and name not in mine)
    }
    return bool(differing) and differing <= _SPLIT_OPTIONS


def _classify(
    key: SupportKey,
    learners: Mapping[str, type | None],
    conditions: Sequence[Refusal],
    rows: Sequence[SupportRow] | None,
) -> Classification:
    """:func:`classify_key` without the stored classifications."""
    table = registered_rows() if rows is None else tuple(rows)
    matched = [row for row in table if row.matches(key, learners)]
    if len(matched) > 1:
        raise RuntimeError(f"support rows {[row.id for row in matched]} all match one fit")
    if matched:
        return Classification(key, learners, matched[0], None, tuple(conditions))
    nearest: tuple[str, tuple[str, ...]] | None = None
    same_engine = only_splits = False
    alpha = dict(key.options).get("submodel_alpha")
    for row in table:
        differing = key.differing_axes(row.key)
        if (
            learners
            and row.stacked_score_learners
            and any(
                learners.get(role) is not cls for role, cls in row.stacked_score_learners.items()
            )
        ):
            differing = (*differing, "learners")
        # A tie with another engine can hide a row-only bound (derivative C-TMLE).
        if (
            nearest is None
            or len(differing) < len(nearest[1])
            or (
                len(differing) == len(nearest[1])
                and not same_engine
                and key.engine == row.key.engine
                and _compare_submodel_alpha(key)
                and alpha != dict(row.key.options).get("submodel_alpha")
            )
            # A tie with a row that differs in anything else would hide the measured fold
            # count (X310).
            or (
                len(differing) == len(nearest[1])
                and not only_splits
                and _only_splits_differ(key, row.key)
            )
        ):
            nearest = (row.id, differing)
            same_engine = key.engine == row.key.engine
            only_splits = _only_splits_differ(key, row.key)
    return Classification(key, learners, None, nearest, tuple(conditions))


_KIND_NAMES: Final[Mapping[str, str]] = {
    "point": "point estimate",
    "wald": "Wald interval",
    "wald_t": "Student t interval",
    "band": "simultaneous band",
    "bootstrap": "bootstrap interval",
    "bootstrap_bca": "BCa bootstrap interval",
    "bootstrap_band": "studentized bootstrap band",
    "derived": "derived estimate",
    "wald_policy": "Wald interval, policy-weighted variance",
    "restricted_mean": "restricted mean",
    "restricted_mean_difference": "restricted mean difference",
}


def _named_axis(axis: str, key: SupportKey, row_key: SupportKey) -> str:
    """``axis`` with the qualifiers, missing-data structures or options on which ``key`` and
    ``row_key`` differ.

    A reader then learns which declaration keeps the nearest row from covering the fit. An
    option reads ``name=value`` with the fit's value when that value is a bool, an integer,
    ``None`` or a word, and its bare name otherwise (a value the fit lacks, a float, a tuple or
    a class name), so the reason never holds a full stop, a comma or a parenthesis inside the
    parentheses, and :func:`cleverly._summary._estimates.plain_support_reason` can still split
    it. When the estimation method differs too, an option the row's method does not have is
    left out unless it is the shared logistic bound. The method axis already names the fit's
    method. The options axis reads its bare name when no other option differs. When the
    splitting differs, the options that describe the splits (:data:`_SPLIT_OPTIONS`) are left
    out, because the splitting axis already names the difference.
    """
    if axis == "qualifiers":
        return f"qualifiers ({' and '.join(sorted(key.qualifiers ^ row_key.qualifiers))})"
    if axis == "missing":
        # The axis also holds a declared intermediate, which is not missing data: name each
        # structure the two keys do not share, so a reader learns which one keeps the row out.
        named = sorted((set(key.missing) ^ set(row_key.missing)) - {"complete"})
        return f"missing ({' and '.join(named)})" if named else axis
    if axis != "options":
        return axis
    mine, theirs = dict(key.options), dict(row_key.options)
    other_method = key.engine != row_key.engine
    other_splitting = key.splitting != row_key.splitting
    named = []
    for name in sorted(mine.keys() | theirs.keys()):
        if name in mine and name in theirs and option_covered(name, mine[name], theirs[name]):
            continue
        if name in _ROW_ONLY_RANGE_OPTIONS and name not in mine:
            # A row's measured tilt range does not bind a fit with no tilt (options_covered).
            continue
        if name == "submodel_alpha" and not _compare_submodel_alpha(key):
            continue
        if other_splitting and name in _SPLIT_OPTIONS:
            continue
        # The outcome bound is shared across point engines, including analytic twins.
        if other_method and name not in theirs and name != "submodel_alpha":
            continue
        value = mine.get(name)
        # A range option reads its bare name: the reason's own sentence gives its value.
        plain = name not in RANGE_OPTIONS and (
            isinstance(value, (bool, int, type(None)))
            or (isinstance(value, str) and value.isidentifier())
        )
        named.append(f"{name}={value!r}" if name in mine and plain else name)
    return f"options ({' and '.join(named)})" if named else axis


def _sentence(text: str) -> str:
    """``text`` as a sentence: opened with a capital letter and closed with a full stop."""
    text = text.strip()
    text = text[:1].upper() + text[1:]
    return text if text.endswith(".") else text + "."


_T21_PROPERTY_GAP: Final = (
    "T21 has no 20-core-bin calibration for this estimate. Only the +0.5 shift "
    "with cap 3 versus natural course was checked with both nuisances correct."
)


def _derivative_interval(estimate: ParameterEstimate, name: str | None, clustered: bool) -> bool:
    """Check the native difference rule, including its data-dependent identity fallback."""
    from .inference import with_components

    if (
        estimate.name != name
        or estimate.leverage is None
        or not estimate.leverage.scales_variance
        or not estimate.leverage.exact
        or tuple((arm.key, arm.gradient) for arm in estimate.leverage.arms)
        != (("arm:1", 1.0), ("arm:0", -1.0))
        or estimate.alpha != 0.05
        or estimate.rule_widened
        or estimate.transform is not None
        or estimate.reference_df is not None
        or estimate.curve_t_reference
        or estimate.covariance_rule != "centered"
        or estimate.bootstrap is not None
        or estimate.policy is not None
        or estimate.outcome_family != "binomial"
        or estimate.scale != "difference"
        or estimate.components is None
        or len(estimate.components) != 2
        or (estimate.n_clusters < estimate.n) != clustered
    ):
        return False
    one, zero = estimate.components
    for arm, code in ((one, 1), (zero, 0)):
        if (
            arm.name != f"{name}[arm {code}]"
            or arm.scale != "level"
            or arm.alpha != estimate.alpha
            or arm.rule_widened
            or arm.transform is not None
            or arm.reference_df is not None
            or arm.curve_t_reference
            or arm.bootstrap is not None
            or arm.leverage is not None
        ):
            return False
    # Validate both the point and curve identities that justify correlated MOVER.
    return with_components(replace(estimate, components=None), one, zero).components is not None


def support_for(
    classification: Classification | None,
    status: str,
    reference_df: float | None = None,
    kind: Kind | None = None,
    *,
    estimand: str | None = None,
    policy: bool = False,
    completed_estimate: ParameterEstimate | None = None,
    shown_reasons: Mapping[str, str] | None = None,
) -> Support:
    """What one estimate carries, from its fit's classification and its final status.

    Called where the status is final: ``stamp_inference`` for a point fit, and the longitudinal
    estimate builders after the parameter status. The estimate needs a ``point`` kind of the
    matched row when its status withholds the interval, a ``wald_t`` kind when it reads a t
    reference, and a ``wald`` kind otherwise. A shown status, the status
    ``"unseen_history_plugin"``, a missing row, a missing kind, a shortfall of the row for the
    kind, each group-A condition, and an in-sample outcome regression too wide for its rows make
    the estimate experimental. Each adds its reason, and a condition or one of those statuses adds
    its roadmap id as evidence.

    Parameters
    ----------
    classification : Classification or None
        The classification of the fit, or ``None`` for an estimate built outside a classified
        fit, which keeps :data:`UNCLASSIFIED`.
    status : str
        The final inference status of the estimate.
    reference_df : float or None, default None
        The degrees of freedom of the estimate's t reference, or ``None`` for the normal
        reference.
    kind : str or None, default None
        The kind the row must license instead of the one the status and the reference give:
        ``"band"`` for a simultaneous band, ``"bootstrap"`` for a percentile interval,
        ``"bootstrap_bca"`` for a BCa interval, and ``"bootstrap_band"`` for a studentized
        bootstrap sup-t band.
    estimand : str or None, default None
        The reported name of the estimate. A point row that declares its targets
        (:attr:`SupportRow.targets`) reads an estimate of any other target, and one without a
        name, as experimental. A simultaneous band is not checked, because its evidence is
        joint, and neither is a longitudinal row, whose estimator checks its own report
        (:func:`qualify_target`). A case-control row reads the name itself
        (:attr:`SupportRow.wald_estimands`). On row ``T21`` the name
        identifies the contrasts covered by property evidence.
    policy : bool, default False
        Whether the estimate reads ``variance="policy_weighted"``. Its interval then needs
        the ``wald_policy`` kind, whichever variance it reports, unless its status withholds
        the interval.
    completed_estimate : ParameterEstimate or None, default None
        The corrected estimate after all required arm counts were observed. Earlier stamps
        cannot establish derivative interval support.
    shown_reasons : mapping of str to str or None, default None
        The sentences a shown status adds here in place of its record's ``shown_reason``, by
        status (:func:`uncounted_arm_reasons`).

    Returns
    -------
    Support
        ``supported`` with the row's evidence and limits when nothing makes the estimate
        experimental, and ``experimental`` with every reason otherwise.

    Examples
    --------
    >>> from cleverly._support import support_for
    >>> support_for(None, "influence_curve").label
    'experimental'
    """
    if classification is None:
        return UNCLASSIFIED
    if kind not in ("band", "bootstrap_band"):
        # A band reads every estimate, so it keeps the condition.
        classification = for_estimate(classification, estimand)
    status_record = None if status == "influence_curve" else STATUS_RECORDS[status]
    withheld = status_record is not None and status_record.interval == "withheld"
    if kind is None and policy and not withheld:
        kind = "wald_policy"
    if kind is None:
        kind = "point" if withheld else ("wald_t" if reference_df is not None else "wald")
    record = _configuration_support(
        classification,
        status,
        reference_df,
        kind,
        shown_reasons,
        estimand=estimand,
        policy=policy,
        completed_estimate=completed_estimate,
    )
    row = classification.row
    if (
        row is None
        or row.targets is None
        or row.key.kind != "point"
        or kind in ("band", "bootstrap_band")
    ):
        return record
    interval = _KIND_INTERVALS.get(kind, "wald")
    if withheld and interval in ("wald", "policy"):
        interval = "point"
    arms = classification.arms
    target = None if arms is None or estimand is None else arms.targets.get(estimand)
    return _qualify_point(record, row, target, interval, arms)


#: The interval each kind shows, for the target check. Every other kind shows the default Wald
#: interval.
_KIND_INTERVALS: Final[Mapping[str, TargetInterval]] = {
    "point": "point",
    "bootstrap": "percentile",
    "bootstrap_bca": "bca",
    "wald_policy": "policy",
}


#: What the support record of an estimate under :data:`UNSEEN_HISTORY_STATUS` says.
UNSEEN_HISTORY_REASON: Final = (
    "The policy uses treatment histories that no unit has, and no study measures the error of the "
    "outcome model there."
)


def _configuration_support(
    classification: Classification,
    status: str,
    reference_df: float | None,
    kind: Kind,
    shown_reasons: Mapping[str, str] | None,
    *,
    estimand: str | None,
    policy: bool,
    completed_estimate: ParameterEstimate | None,
) -> Support:
    """The record of a classified fit's configuration, before any target check."""
    record = None if status == "influence_curve" else STATUS_RECORDS[status]
    row = classification.row
    reasons: list[str] = []
    evidence: list[str] = []
    if row is None and not {LEARNED_RULE_FAMILY, OPTIMAL_RULE_FAMILY, "learned"}.isdisjoint(
        classification.key.family
    ):
        if (estimand or "").startswith(_FIXED_RULE_VALUES):
            reasons.append(FIXED_BESIDE_LEARNED_REASON)
        elif OPTIMAL_RULE_FAMILY in classification.key.family:
            reasons.append(OPTIMAL_RULE_REASON)
        else:
            reasons.append(LEARNED_RULE_REASON)
        if NO_FOLD_COVARIANCE in classification.key.qualifiers and not (estimand or "").startswith(
            _FIXED_RULE_VALUES
        ):
            reasons.append(NO_FOLD_COVARIANCE_REASON)
    elif row is None:
        text = "No registered study covers this configuration."
        if classification.nearest is not None:
            nearest_id, axes = classification.nearest
            nearest = next((r for r in registered_rows() if r.id == nearest_id), None)
            study = "" if nearest is None or not nearest.evidence else f" ({nearest.evidence[0]})"
            if nearest is not None:
                axes = tuple(_named_axis(axis, classification.key, nearest.key) for axis in axes)
            text += f" Nearest row: {nearest_id}{study}, differing on {', '.join(axes)}."
            if nearest is not None:
                extra = range_reason(classification.key, nearest.key)
                if extra is not None:
                    text += f" {extra}"
                # A closer row of a different procedure may share this bound even
                # though no measured row of the fitted procedure does.
                key = _analytic_riesz_twin(classification.key) or classification.key
                alpha = dict(key.options).get("submodel_alpha")
                if (
                    key.kind == "point"
                    and key.engine != nearest.key.engine
                    and _compare_submodel_alpha(key)
                    and alpha == dict(nearest.key.options).get("submodel_alpha")
                ):
                    measured = {
                        dict(candidate.key.options).get("submodel_alpha")
                        for candidate in registered_rows()
                        if candidate.key.engine == key.engine
                    }
                    if measured and alpha not in measured:
                        text += " No registered study of this procedure used this submodel_alpha."
        reasons.append(text)
    elif not row.licenses(kind, classification.key.family):
        if kind in row.kinds:
            covered = sorted(dict(row.kind_families)[kind])
            reasons.append(
                f"Row {row.id} licenses the {_KIND_NAMES[kind]} for the families "
                f"{', '.join(covered)} only."
            )
        else:
            reasons.append(f"Row {row.id} licenses no {_KIND_NAMES[kind]} for this estimate.")
    else:
        reasons.extend(text for shortfall_kind, text in row.shortfalls if shortfall_kind == kind)
        adaptive = adaptive_nuisance_shortfall(classification, kind)
        if adaptive is not None:
            reasons.append(adaptive)
            if classification.key.dependence == "t":
                # The few-cluster regime gate cites its finding; B2 is theory and cites none.
                evidence.append("F28")
    qualification = ""
    if classification.flexible_estimated:
        reasons.append(classification.flexible_estimated)
    reasons.extend(classification.density_gaps)
    if classification.t21_targets is not None:
        if estimand not in classification.t21_targets:
            reasons.append(_T21_PROPERTY_GAP)
        else:
            qualification = (
                " At 20 core bins this contrast has Python property evidence only, with both "
                "nuisances correct. This gives no robustness or comparator claim."
            )
    if row is not None and row.derivative_target is not None:
        withheld = record is not None and record.interval == "withheld"
        if estimand not in classification.derivative_estimands:
            target = (
                "binary ATE"
                if row.derivative_target == "binary"
                else "difference between the second and first encoded arms (1 vs 0 in the study)"
            )
            reasons.append(
                f"The derivative C-TMLE study checked only the {target} for this design."
            )
        if not (withheld and kind == "point") and (
            kind != "wald"
            or policy
            or reference_df is not None
            or completed_estimate is None
            or not _derivative_interval(
                completed_estimate, estimand, row.key.dependence == "clustered"
            )
        ):
            reasons.append("The derivative C-TMLE study did not check this interval procedure.")
    if row is not None:
        if estimand is not None:
            estimand = classification.arm_aliases.get(estimand, estimand)
        shortfall = row._case_control_shortfall(estimand)
        if shortfall is not None:
            reasons.append(shortfall)
    for condition in classification.conditions:
        reasons.append(_sentence(condition.condition))
        if condition.roadmap is not None:
            evidence.append(condition.roadmap)
    wide = design_width_reason(classification, kind)
    if wide is not None:
        reasons.append(wide)
    if replicate_below_floor(classification.key, reference_df):
        reasons.append(REPLICATE_BELOW_FLOOR_REASON)
    if record is not None and record.interval == "shown":
        applied = {status}
        if classification.key.dependence == "below_floor":
            applied.add("few_cluster_plugin")
        for name, shown in STATUS_RECORDS.items():
            if name in applied and shown.shown_reason is not None:
                reasons.append((shown_reasons or {}).get(name, shown.shown_reason))
                if shown.reopened_by is not None:
                    evidence.append(shown.reopened_by)
    if record is not None and status == UNSEEN_HISTORY_STATUS:
        # The point estimate itself reads the extrapolation, so no row's evidence covers it.
        reasons.append(UNSEEN_HISTORY_REASON)
        if record.reopened_by is not None:
            evidence.append(record.reopened_by)
    outcome = _outcome_condition(classification.key)
    if outcome == UNDECLARED_BOUNDS:
        if kind != "point":
            reasons.append(outcome)
        outcome = None
    # A standing condition qualifies the interval and never makes it experimental.
    cluster = _cluster_condition(classification.key, kind)
    assumption = "".join(f" {text}" for text in (outcome, cluster) if text)
    if reasons:
        return Support(
            "experimental",
            " ".join(reasons) + assumption,
            _unique(evidence),
            row=None if row is None else row.id,
            limits=() if row is None else row.limits,
        )
    assert row is not None
    rate = (
        STRUCTURAL_RATE_CONDITION_SENTENCE
        if classification.key.engine == ("snmm",)
        else RATE_CONDITION_SENTENCE
    )
    return Support(
        "supported",
        f"Row {row.id} covers this configuration.{qualification}{assumption}"
        + ("" if kind == "point" else f" {rate}"),
        row.evidence,
        row=row.id,
        limits=row.limits,
    )


def uncounted_arm_reasons(supports: Iterable[Support]) -> Mapping[str, str] | None:
    """What :data:`SPARSE_ARM_STATUS` says of a band or a bootstrap where its record does not fit.

    Parameters
    ----------
    supports : iterable of Support
        The support of each estimate it covers.

    Returns
    -------
    mapping of str to str, or None
        ``shown_reasons`` for :func:`support_for`: the no-count sentence when one of ``supports``
        states it, then the sentence of few deciding rows, then the one of cells whose outcome
        never varies, and ``None``, the record's own
        sentence, otherwise.
    """
    reasons = [support.reason for support in supports]
    for text in (ARM_COUNT_UNAVAILABLE_REASON, SPARSE_ROWS_REASON, CONSTANT_OUTCOME_REASON):
        if any(text in reason for reason in reasons):
            return {SPARSE_ARM_STATUS: text}
    return None


def adaptive_nuisance_shortfall(classification: Classification, kind: Kind) -> str | None:
    """The shortfall of a fit with an adaptive nuisance learner, if any.

    It applies to every kind but ``point``, on a key that has a row. On the ``t`` tier, a key
    with ``adaptive_nuisance`` takes :data:`ADAPTIVE_IN_SAMPLE_REASON` in sample with a learner
    outside the Donsker classes, and :data:`ADAPTIVE_UNMEASURED_REASON` otherwise: below 40
    clusters the label covers no adaptive learner (X54 part (h)). Off it, an in-sample key with
    ``in_sample_adaptive`` takes :data:`IN_SAMPLE_ADAPTIVE_REASON` (X129, B2): no Donsker
    argument covers its remainder. An in-sample learned-rule key reads its learners itself
    (condition C5a), so B2 adds nothing there. The sentence makes the estimate experimental;
    its interval stays shown.

    Parameters
    ----------
    classification : Classification
        The fit's classification.
    kind : str
        The kind the estimate needs from its row.

    Returns
    -------
    str or None
        The sentence, or ``None`` when no shortfall applies.
    """
    row = classification.row
    key = classification.key
    if row is None or kind == "point":
        return None
    if key.dependence == "t" and ADAPTIVE_NUISANCE in key.qualifiers:
        if "in_sample" in key.splitting and IN_SAMPLE_ADAPTIVE in key.qualifiers:
            return ADAPTIVE_IN_SAMPLE_REASON.format(row=row.id)
        return ADAPTIVE_UNMEASURED_REASON.format(row=row.id)
    if IN_SAMPLE_ADAPTIVE in key.qualifiers and "outcome_learner_family" not in dict(key.options):
        return IN_SAMPLE_ADAPTIVE_REASON.format(row=row.id)
    return None


#: The opening of the text of the truncation condition, which identifies it: the condition
#: names no roadmap item, since no missing study would license a bound inside the range of the
#: true propensity (X182-F5).
TRUNCATION_OPENING: Final[str] = "The treatment mechanism is truncated at g_bounds="

#: The fixed bound a point fit's studies are read as running when its row names none in
#: :data:`~cleverly._support_rows.STUDIED_G_BOUNDS`: the threshold
#: :func:`~cleverly._inference_status.measured_truncation` applies.
DEFAULT_STUDIED_POINT_G_BOUNDS: Final[tuple[float, float]] = STACKED_MEASURED_G_BOUNDS

#: The cumulative bound a longitudinal fit's studies are read as running: R ``ltmle``'s fixed
#: default, which ``g_bounds="auto"`` equals up to an effective size of 3,702 and is narrower
#: than above it. No longitudinal study ran a bound narrower than 0.01.
DEFAULT_STUDIED_CUMULATIVE_G_BOUNDS: Final[tuple[float, float]] = (0.01, 1.0)

#: The advice the truncation condition gives.
TRUNCATION_ALTERNATIVE: Final[str] = (
    "Keep g_bounds='auto', or a bound at least as wide, and report the share truncated with "
    "diagnostics.support()."
)

#: The advice the truncation condition gives on a longitudinal fit, whose ``"auto"`` is never
#: narrower than the studied bound.
TRUNCATION_LONGITUDINAL_ALTERNATIVE: Final[str] = (
    "Keep g_bounds='auto', or a bound at least as wide, and report the share truncated with "
    "diagnostics.support()."
)

#: The relative tolerance of a bound comparison, so that a pair resolved from ``"auto"`` and
#: passed back (a derived contrast, the sweep row at the fitted pair) stays covered.
_BOUND_TOLERANCE: Final[float] = 1e-9


def _as_wide(pair: tuple[float, float], reference: tuple[float, float]) -> bool:
    """Whether ``pair`` is at least as wide as ``reference``, within the tolerance."""
    lower, upper = pair
    return lower <= reference[0] * (1.0 + _BOUND_TOLERANCE) and upper >= reference[1] * (
        1.0 - _BOUND_TOLERANCE
    )


def _bound_texts(pair: tuple[float, float], reference: tuple[float, float]) -> tuple[str, str]:
    """Both pairs as text, each endpoint readable as different from the one it is held to."""
    lower, studied_lower = distinct_texts(pair[0], reference[0])
    upper, studied_upper = distinct_texts(pair[1], reference[1])
    return f"({lower}, {upper})", f"({studied_lower}, {studied_upper})"


def truncation_reason(
    pairs: Iterable[tuple[tuple[float, float], bool]],
    n: float | None,
    *,
    studied: tuple[float, float] | None = None,
    longitudinal: bool = False,
) -> str | None:
    """The sentence of a fixed treatment bound narrower than every covered bound, if any.

    A fixed bound inside the range of the true propensity leaves the remainder
    ``E[(g - g_b) / g_b (Q_hat - Q)]``, first order and outside the influence curve, so the
    interval misses it and the estimate is no longer doubly robust (X182-F5). A bound is covered
    when it is at least as wide as the bound the studies ran (``studied``, else the default
    threshold) or as ``"auto"`` resolved at ``n``, which truncates a subset of the rows the
    default does. A longitudinal ``"auto"`` resolves to at most the studied ``(0.01, 1)``, so
    a longitudinal bound is compared with the studied bound alone.

    Parameters
    ----------
    pairs : iterable of (tuple of float, bool)
        Each bound the estimate divides by, with whether it is the ATT/ATC bound.
    n : float or None
        The sample size a point ``"auto"`` is resolved at, or ``None`` to skip that comparison.
    studied : tuple of float or None, default None
        The bound the matched row's studies ran, or ``None`` for the default threshold.
    longitudinal : bool, default False
        Whether the bound is on a cumulative longitudinal product.

    Returns
    -------
    str or None
        The sentences, or ``None`` when every bound is covered.

    Examples
    --------
    >>> from cleverly._support import truncation_reason
    >>> truncation_reason([((0.01, 0.99), False)], 1000) is None
    True
    >>> truncation_reason([((0.3, 0.7), False)], 1000).startswith("The treatment mechanism")
    True
    """
    from .utils.bounds import resolve_g_bounds

    if studied is None:
        studied = (
            DEFAULT_STUDIED_CUMULATIVE_G_BOUNDS if longitudinal else DEFAULT_STUDIED_POINT_G_BOUNDS
        )
    for pair, for_att in pairs:
        if _as_wide(pair, studied):
            continue
        auto = (
            resolve_g_bounds("auto", n, for_att=for_att)
            if not longitudinal and n is not None and (for_att or n >= 3)
            else None
        )
        if auto is not None and _as_wide(pair, auto):
            continue
        default = "" if longitudinal else ", and than the default at this sample size"
        advice = TRUNCATION_LONGITUDINAL_ALTERNATIVE if longitudinal else TRUNCATION_ALTERNATIVE
        fitted, ran = _bound_texts(pair, studied)
        return (
            f"{TRUNCATION_OPENING}{fitted}, narrower than the bound its studies ran, "
            f"{ran}{default}. A bound inside the range of the true propensity "
            "leaves a first-order remainder the interval does not include, and the estimate is "
            f"no longer doubly robust. {advice}"
        )
    return None


def is_truncation_condition(condition: Refusal) -> bool:
    """Whether ``condition`` is the truncation condition of :func:`truncation_reason`.

    Parameters
    ----------
    condition : Refusal
        A group-A condition.

    Returns
    -------
    bool
        ``True`` for the truncation condition.
    """
    return condition.condition.startswith(TRUNCATION_OPENING)


def _with_truncation(classification: Classification, reason: str | None) -> Classification:
    """``classification`` with its truncation condition replaced by one for ``reason``.

    A matched fit only: a fit with no row is experimental already.
    """
    from ._refusal import RefusalReason

    kept = tuple(c for c in classification.conditions if not is_truncation_condition(c))
    if reason is not None and classification.row is not None:
        advice = (
            TRUNCATION_ALTERNATIVE
            if reason.endswith(TRUNCATION_ALTERNATIVE)
            else TRUNCATION_LONGITUDINAL_ALTERNATIVE
        )
        kept = (*kept, Refusal(RefusalReason.INFERENCE_GAP, reason, alternative=advice))
    return replace(classification, conditions=kept)


#: The opening of the text of the score condition, which identifies it (X150-F6).
SCORE_OPENING: Final[str] = "Targeting did not solve the score equation for "

#: The advice the score condition gives.
SCORE_ALTERNATIVE: Final[str] = (
    "Raise max_iter (and max_outer on DRTMLE), and read result.diagnostics.score_equations() "
    "and the positivity diagnostics."
)

#: The opening of the text of the outcome-floor condition, which identifies it.
FLOOR_OPENING: Final[str] = "Few events support the predictions near the edge of the outcome range"

#: The advice the outcome-floor condition gives.
FLOOR_ALTERNATIVE: Final[str] = (
    "Collapse rare groups, or use a sample with more events, and read "
    "result.diagnostics.score_equations()."
)

#: The opening of the text of the separation condition, which identifies it.
SEPARATION_OPENING: Final[str] = "A targeting step has no finite solution on some rows"

#: Score-check row kinds that are not an unsolved equation: a software-defect identity, and
#: a diagnostic that cannot fail.
_NOT_AN_EQUATION: Final[frozenset[str]] = frozenset({"identity", "diagnostic"})


def score_reason(check: Any) -> str | None:
    """The sentence of a score check that failed, if it failed.

    A fit whose targeting left a score equation unsolved is not fully targeted: its estimate
    and interval rest on an equation that does not hold (X150-F6). The rows of
    ``score_check()`` that judge an equation decide it; an ``identity`` row is a software
    defect and is left to the check itself.

    Parameters
    ----------
    check : ScoreCheck
        The fit's score check at the default tolerance.

    Returns
    -------
    str or None
        The sentences, or ``None`` when every equation is solved.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> from cleverly._support import score_reason
    >>> row = SimpleNamespace(name="ate", kind="fluctuation", passed=False, score=4.0,
    ...                       threshold=1.0)
    >>> score_reason(SimpleNamespace(rows=(row,))).startswith("Targeting did not solve")
    True
    >>> score_reason(SimpleNamespace(rows=())) is None
    True

    A zero score with a zero threshold (a zero standard error) is solved:

    >>> solved = SimpleNamespace(name="mean", kind="fluctuation", passed=False, score=0.0,
    ...                          threshold=0.0)
    >>> score_reason(SimpleNamespace(rows=(solved,))) is None
    True
    """
    # A zero score meets any threshold, a zero one included: that equation is solved.
    failed = [
        row
        for row in check.rows
        if not row.passed and row.kind not in _NOT_AN_EQUATION and float(row.score) != 0.0
    ]
    if not failed:
        return None
    ratios = [
        abs(float(row.score)) / float(row.threshold) if float(row.threshold) > 0 else float("inf")
        for row in failed
    ]
    names = [str(row.name) for row in failed]
    shown = ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
    largest = max(ratios)
    if math.isfinite(largest):
        size = f"{largest:.3g} times its threshold"
    elif any(float(row.threshold) == 0.0 for row in failed):
        size = (
            "above its threshold, which is zero because the standard error it is scaled "
            "from is zero"
        )
    else:
        # An infinite or undefined score against a positive threshold.
        size = "not finite, so it cannot meet its threshold"
    return (
        f"{SCORE_OPENING}{shown}: the largest score is {size} "
        f"({names[ratios.index(largest)]}). The estimate is "
        f"not fully targeted, and its interval may be wrong. {SCORE_ALTERNATIVE}"
    )


def _unsolved_row(row: Any, tolerance: float) -> bool:
    """Whether one longitudinal solver row left its score unsolved, read from the score alone.

    Under a declared stopping rule the walk is held to the threshold it stopped at, so the row
    fails when the largest score over that threshold exceeds one (``rule_ratio``), as a point
    fit's ``score_check()`` judges a declared rule. Under ``stopping="relative"`` it fails when
    the relative score exceeds ``tolerance``. The solver's ``converged`` flag does not decide
    it: a node that stopped on another criterion (a separated cell, a drift loop) with its
    score solved is the targeted fit, as X150-F6 reads a point fit.
    """
    ratio = getattr(row, "rule_ratio", None)
    if ratio is not None:
        return bool(float(ratio) > 1.0)
    return bool(abs(float(row.relative_score)) > tolerance)


def longitudinal_score_reason(check: Any) -> str | None:
    """The sentence of a longitudinal fit whose targeting left a score unsolved, if one did.

    The longitudinal analogue of :func:`score_reason` (X182-F10). A node whose fluctuation
    stopped before it solved its score, at ``max_iter`` under a binding ``step_bound=``, leaves
    the estimate not fully targeted. Each row of the report is read by its score alone
    (:func:`_unsolved_row`): the relative score against the report's tolerance, or the declared
    rule's ratio under a declared rule.

    Parameters
    ----------
    check : LongitudinalScoreDiagnostics
        The fit's score report at the default tolerance.

    Returns
    -------
    str or None
        The sentences, or ``None`` when every node solved its score.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> from cleverly._support import longitudinal_score_reason
    >>> row = SimpleNamespace(regimen="low", time=3, cause=None, horizon=None, component=None,
    ...                       draw=None, converged=False, relative_score=0.03, rule_ratio=None)
    >>> longitudinal_score_reason(SimpleNamespace(rows=(row,), tolerance=1e-3))[:40]
    'Targeting did not solve the score equati'
    >>> solved = SimpleNamespace(**{**vars(row), "relative_score": 2e-5})
    >>> longitudinal_score_reason(SimpleNamespace(rows=(solved,), tolerance=1e-3)) is None
    True
    >>> met = SimpleNamespace(**{**vars(row), "relative_score": 1.2e-3, "rule_ratio": 0.9})
    >>> longitudinal_score_reason(SimpleNamespace(rows=(met,), tolerance=1e-3)) is None
    True
    """
    from .validation._longitudinal_summary import _score_node

    tolerance = float(check.tolerance)
    failed = [row for row in check.rows if _unsolved_row(row, tolerance)]
    if not failed:
        return None
    names = [_score_node(row) for row in failed]
    shown = ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
    relative = [row for row in failed if getattr(row, "rule_ratio", None) is None]
    ruled = [row for row in failed if getattr(row, "rule_ratio", None) is not None]
    parts = []
    if relative:
        largest = max(abs(float(row.relative_score)) for row in relative)
        parts.append(
            f"the largest relative score is {largest:.3g} against a tolerance of {tolerance:g}"
        )
    if ruled:
        ratio = max(float(row.rule_ratio) for row in ruled)
        parts.append(f"the walk stopped at {ratio:.3g} times its declared rule's threshold")
    stopped = sum(not row.converged for row in failed)
    if stopped:
        parts.append(
            f"{stopped} of these {'node' if stopped == 1 else 'nodes'} stopped before the "
            "targeting step converged"
        )
    detail = ", ".join(parts[:-1]) + (", and " if len(parts) > 1 else "") + parts[-1]
    return (
        f"{SCORE_OPENING}{shown}: {detail}. The estimate is not fully targeted, and its "
        f"interval may be wrong. {SCORE_ALTERNATIVE}"
    )


def is_score_condition(condition: Refusal) -> bool:
    """Whether ``condition`` is the score condition of :func:`score_reason`.

    Parameters
    ----------
    condition : Refusal
        A group-A condition.

    Returns
    -------
    bool
        ``True`` for the score condition.
    """
    return condition.condition.startswith(SCORE_OPENING)


def with_score_condition(classification: Classification, reason: str | None) -> Classification:
    """``classification`` with its score condition replaced by one for ``reason``.

    Parameters
    ----------
    classification : Classification
        The fit's classification.
    reason : str or None
        The sentences of :func:`score_reason`, or ``None`` to remove the condition.

    Returns
    -------
    Classification
        The classification. A fit with no matched row gains no condition.
    """
    from ._refusal import RefusalReason

    kept = tuple(c for c in classification.conditions if not is_score_condition(c))
    if reason is not None and classification.row is not None:
        kept = (
            *kept,
            Refusal(RefusalReason.INFERENCE_GAP, reason, alternative=SCORE_ALTERNATIVE),
        )
    return replace(classification, conditions=kept)


def floor_reason(check: Any) -> str | None:
    """The sentence of a fit whose clipped predictions rest on few events, if any do.

    Parameters
    ----------
    check : ScoreCheck or LongitudinalScoreDiagnostics
        The fit's score report.  Its rows hold each solve's outcome floor.

    Returns
    -------
    str or None
        The sentence, or ``None`` when no floor has too few events
        (:attr:`~cleverly.utils.bounds.OutcomeFloor.few_events`).
    """
    return few_event_reason([getattr(row, "outcome_floor", None) for row in check.rows])


def few_event_reason(floors: Iterable[Any], *, near: str = "0.0005") -> str | None:
    """The sentence of :func:`floor_reason` for the outcome floors of a fit's solves.

    Parameters
    ----------
    floors : iterable of OutcomeFloor or None
        The floor of each solve, ``None`` for a solve without one.
    near : str, default="0.0005"
        The largest floor of the fit, as text.  Dose-response curves use a smaller one.

    Returns
    -------
    str or None
        The sentence, or ``None`` when no floor has too few events.
    """
    if not any(floor is not None and floor.few_events for floor in floors):
        return None
    return (
        f"{FLOOR_OPENING}. A group has initial predictions within {near} of an end of the "
        "outcome range, and fewer than 10 effective events or effective residuals. No study "
        "covers the outcome floor there"
    )


def _is_floor_condition(condition: Refusal) -> bool:
    return condition.condition.startswith(FLOOR_OPENING)


def for_estimate(classification: Classification, name: str | None) -> Classification:
    """``classification`` as one estimate of the fit reads it.

    Parameters
    ----------
    classification : Classification
        The fit's classification.
    name : str or None
        The estimate's reported name, or ``None`` for a reader of the whole fit.

    Returns
    -------
    Classification
        The classification, without its few-events condition when ``name`` is one of
        :attr:`Classification.enough_events`.
    """
    if name is None or name not in classification.enough_events:
        return classification
    kept = tuple(c for c in classification.conditions if not _is_floor_condition(c))
    return replace(classification, conditions=kept)


def with_floor_condition(
    classification: Classification,
    reason: str | None,
    enough_events: frozenset[str] = frozenset(),
) -> Classification:
    """``classification`` with its outcome-floor condition replaced by one for ``reason``.

    Parameters
    ----------
    classification : Classification
        The fit's classification.
    reason : str or None
        The sentence of :func:`floor_reason`, or ``None`` to remove the condition.
    enough_events : frozenset of str, default empty
        The estimates that read none of the solves behind ``reason``
        (:attr:`Classification.enough_events`).

    Returns
    -------
    Classification
        The classification. A fit with no matched row gains no condition.
    """
    from ._refusal import RefusalReason

    kept = tuple(c for c in classification.conditions if not _is_floor_condition(c))
    if reason is not None and classification.row is not None:
        kept = (
            *kept,
            Refusal(RefusalReason.INFERENCE_GAP, reason, alternative=FLOOR_ALTERNATIVE),
        )
        return replace(classification, conditions=kept, enough_events=enough_events)
    return replace(classification, conditions=kept, enough_events=frozenset())


def with_separation_condition(classification: Classification, separated: bool) -> Classification:
    """``classification`` with or without its separation condition.

    Parameters
    ----------
    classification : Classification
        The fit's classification.
    separated : bool
        Whether an estimate that keeps its interval may average rows on which a targeting
        step has no finite solution (:attr:`~cleverly.fluctuation.Fluctuation.separation`).

    Returns
    -------
    Classification
        The classification. A fit with no matched row gains no condition.
    """
    from ._refusal import RefusalReason

    kept = tuple(
        c for c in classification.conditions if not c.condition.startswith(SEPARATION_OPENING)
    )
    if separated and classification.row is not None:
        text = (
            f"{SEPARATION_OPENING}. The fit reproduces their outcomes, so an interval that "
            "averages over them leaves out their variance. No study covers this case"
        )
        kept = (
            *kept,
            Refusal(RefusalReason.INFERENCE_GAP, text, alternative=FLOOR_ALTERNATIVE),
        )
    return replace(classification, conditions=kept)


def without_truncation(classification: Classification | None) -> Classification | None:
    """``classification`` without its truncation condition.

    A policy fit classifies as bounded before its nuisances exist, and drops the condition
    once :attr:`~cleverly.interventions.PolicySet.reads_bounded_probability` is false.

    Parameters
    ----------
    classification : Classification or None
        The fit's classification.

    Returns
    -------
    Classification or None
        The classification without the condition, or ``None``.
    """
    return None if classification is None else _with_truncation(classification, None)


def _point_bounded_groups(
    estimator: Any, data: Any, key: SupportKey, estimands: Sequence[str]
) -> tuple[str, ...]:
    """The target groups of a point fit whose estimate divides by a bounded probability."""
    if divides_by_declaration(data):
        return ()
    options = dict(key.options)
    if key.engine == ("riesz_tmle",) and options.get("representer") != "analytic":
        # A direct representer divides by no treatment probability.
        return ()
    if (
        getattr(estimator, "_axis", None) == "policy"
        and data.treatment_kind != "vector"
        and data.is_continuous_treatment
    ):
        # A dose's density ratio is not bounded.
        return ()
    from .targets import groups_for

    reader = getattr(estimator, "_groups", None) or groups_for
    try:
        names = reader(estimands)
    except KeyError:
        # A caller that passes reported names, such as ``cate_projection[reg[1]]``, rather
        # than estimands: the mean family's pair, which every group but the ATT and ATC reads,
        # keeps the classification from failing on a name.
        names = ["mean"]
    return tuple(group for group in names if group not in ("ipsi", "natural_course"))


def point_truncation(
    classification: Classification,
    estimator: Any,
    data: Any,
    estimands: Sequence[str],
    *,
    g_bounds: tuple[float, float] | None = None,
    g_bounds_conditional: tuple[float, float] | None = None,
) -> Classification:
    """``classification`` with the truncation condition of the bounds the fit targets.

    Parameters
    ----------
    classification : Classification
        The point fit's classification.
    estimator : TMLE
        The estimator.
    data : CausalData
        The prepared data.
    estimands : sequence of str
        The resolved estimand names.
    g_bounds : tuple of float or None, default None
        The mean-family pair the fit targets, or ``None`` for the estimator's own.
    g_bounds_conditional : tuple of float or None, default None
        The ATT/ATC pair the fit targets, or ``None`` for the estimator's own.

    Returns
    -------
    Classification
        The classification, with any earlier truncation condition replaced.
    """
    from ._support_rows import STUDIED_G_BOUNDS
    from .utils.bounds import CONDITIONAL_GROUPS, g_bounds_for, resolve_g_bounds

    groups = _point_bounded_groups(estimator, data, classification.key, estimands)
    if classification.row is None or not groups:
        return _with_truncation(classification, None)
    bounds_n = getattr(estimator, "_bounds_n", None)
    n = float(bounds_n(data)) if callable(bounds_n) else float(data.n)
    spec: Any = getattr(estimator, "g_bounds", "auto")
    mean = g_bounds or resolve_g_bounds(spec, n, for_att=False)
    conditional = g_bounds_conditional or resolve_g_bounds(spec, n, for_att=True)
    pairs = dict.fromkeys(
        (g_bounds_for(group, mean, conditional), group in CONDITIONAL_GROUPS) for group in groups
    )
    reason = truncation_reason(pairs, n, studied=STUDIED_G_BOUNDS.get(classification.row.id))
    return _with_truncation(classification, reason)


#: The opening of the text of the floor condition, which identifies it (X182-F7).
NUISANCE_FLOOR_OPENING: Final[str] = "The estimated "

#: The floor every registered study ran on the missingness and intermediate mechanisms.
STUDIED_NUISANCE_BOUND: Final[float] = 0.01

#: The advice the floor condition gives.
NUISANCE_FLOOR_ALTERNATIVE: Final[str] = (
    f"Keep nuisance_bound at {STUDIED_NUISANCE_BOUND} or below, and report the share bounded "
    "with diagnostics.support()."
)

_FLOOR_TAIL: Final[str] = "is bounded below at nuisance_bound="


def nuisance_floor_reason(floor: float, mechanisms: Sequence[str]) -> str | None:
    """The sentence of a missingness or intermediate floor above the studied one, if any.

    ``nuisance_bound`` floors the estimated probabilities the clever covariate divides by on a
    fit with missing outcomes, missing treatments or an intermediate. A floor above the smallest
    true probability leaves ``E[(pi - pi_b) / pi_b (Q_hat - Q)]``, first order and outside the
    influence curve, as a narrow ``g_bounds`` does (X182-F7). Every registered study ran
    :data:`STUDIED_NUISANCE_BOUND`.

    Parameters
    ----------
    floor : float
        The effective ``nuisance_bound``.
    mechanisms : sequence of str
        The floored mechanisms the fit divides by. Empty means the floor moves nothing.

    Returns
    -------
    str or None
        The sentences, or ``None`` when the floor is covered or reaches nothing.

    Examples
    --------
    >>> from cleverly._support import nuisance_floor_reason
    >>> nuisance_floor_reason(0.01, ["outcome missingness mechanism"]) is None
    True
    >>> nuisance_floor_reason(0.3, ["outcome missingness mechanism"]).startswith("The estimated")
    True
    """
    if not mechanisms or floor <= STUDIED_NUISANCE_BOUND * (1.0 + _BOUND_TOLERANCE):
        return None
    named = " and ".join(mechanisms)
    verb = "are" if len(mechanisms) > 1 else "is"
    tail = _FLOOR_TAIL if verb == "is" else _FLOOR_TAIL.replace("is ", "are ", 1)
    applied, studied = distinct_texts(floor, STUDIED_NUISANCE_BOUND)
    return (
        f"{NUISANCE_FLOOR_OPENING}{named} {tail}{applied}, above the floor "
        f"{studied} every study ran. A floor inside the range of the true "
        "probability leaves a first-order remainder the interval does not include, and the "
        f"estimate is no longer doubly robust. {NUISANCE_FLOOR_ALTERNATIVE}"
    )


def is_nuisance_floor_condition(condition: Refusal) -> bool:
    """Whether ``condition`` is the floor condition of :func:`nuisance_floor_reason`.

    Parameters
    ----------
    condition : Refusal
        A group-A condition.

    Returns
    -------
    bool
        ``True`` for the floor condition.
    """
    text = condition.condition
    return text.startswith(NUISANCE_FLOOR_OPENING) and " bounded below at nuisance_bound=" in text


def _with_nuisance_floor(classification: Classification, reason: str | None) -> Classification:
    """``classification`` with its floor condition replaced by one for ``reason``."""
    from ._refusal import RefusalReason

    kept = tuple(c for c in classification.conditions if not is_nuisance_floor_condition(c))
    if reason is not None and classification.row is not None:
        kept = (
            *kept,
            Refusal(RefusalReason.INFERENCE_GAP, reason, alternative=NUISANCE_FLOOR_ALTERNATIVE),
        )
    return replace(classification, conditions=kept)


def point_nuisance_floor(
    classification: Classification,
    estimator: Any,
    data: Any,
    *,
    nuisance_bound: float | None = None,
) -> Classification:
    """``classification`` with the floor condition of the missingness and intermediate bound.

    It reads the data flags that decide ``TMLEConfig.bounded_mechanisms``, apart from the
    treatment groups: the natural course, IPSI and a declared treatment mechanism divide by the
    floored missingness mechanism too. A direct representer fits no missingness mechanism.

    Parameters
    ----------
    classification : Classification
        The point fit's classification.
    estimator : TMLE
        The estimator.
    data : CausalData
        The prepared data.
    nuisance_bound : float or None, default None
        The floor the fit targets, or ``None`` for the estimator's own.

    Returns
    -------
    Classification
        The classification, with any earlier floor condition replaced.
    """
    options = dict(classification.key.options)
    direct = (
        classification.key.engine == ("riesz_tmle",) and options.get("representer") != "analytic"
    )
    mechanisms = (
        []
        if direct
        else [
            name
            for name, present in (
                ("outcome missingness mechanism", data.has_missing_outcome),
                ("treatment missingness mechanism", data.has_missing_treatment),
                ("intermediate mechanism", data.has_intermediate),
            )
            if present
        ]
    )
    floor = getattr(estimator, "nuisance_bound", STUDIED_NUISANCE_BOUND)
    floor = float(floor if nuisance_bound is None else nuisance_bound)
    return _with_nuisance_floor(classification, nuisance_floor_reason(floor, mechanisms))


def _bounded_node(kind: str, ratio: str) -> bool:
    """Whether ``g_bounds`` reaches the treatment factor of a node of ``kind``.

    It bounds categorical factors only: a dose's density is not bounded, and a mixed node's
    categorical factor is bounded on the density route and reached by no bound on the classifier
    route. A categorical node counts as bounded on either route, since a static regime there
    divides by its fitted probability whatever the route of a policy.
    """
    if kind == "continuous":
        return False
    return kind != "mixed" or ratio == "density"


def longitudinal_truncation(
    classification: Classification, estimator: Any, data: Any, known_nodes: Iterable[str]
) -> Classification:
    """``classification`` with the truncation condition of a longitudinal fit's cumulative bound.

    The bound is on the cumulative product, so any estimated treatment or censoring factor in it
    brings the condition; a dose's density and a classifier ratio are not bounded
    (:func:`_bounded_node`). Exempt: a direct representer, the baselines whose bound moves only
    diagnostics (``gcomp``, ``parametric_gformula``), an IPSI fit without an estimated
    censoring factor (its treatment factors are tilts), and a fit whose every factor is known.

    Parameters
    ----------
    classification : Classification
        The fit's classification.
    estimator : LTMLE
        The estimator.
    data : LongitudinalData
        The prepared panel.
    known_nodes : iterable of str
        The declared factors, ``known_treatment@t`` or ``known_censoring@t``.

    Returns
    -------
    Classification
        The classification, with any earlier truncation condition replaced.
    """
    if classification.row is None or getattr(estimator, "_direct", False):
        return _with_truncation(classification, None)
    ratio = _resolved_ratio(estimator, data) if hasattr(estimator, "ratio") else "density"
    reason = longitudinal_bound_reason(
        str(getattr(estimator, "_estimator", "")),
        data,
        known_nodes,
        ratio,
        # The pair the fit runs at: "auto" resolved at the panel's effective size, or the
        # pair a parent fit froze, so the classification and the fit read one bound.
        estimator._cumulative_bounds(data),
        classification.row.id,
    )
    return _with_truncation(classification, reason)


def longitudinal_bound_reason(
    engine: str,
    data: Any,
    known_nodes: Iterable[str],
    ratio: str,
    bounds: tuple[float, float],
    row: str,
) -> str | None:
    """The truncation sentence of a longitudinal fit of a matched row at ``bounds``, if any.

    Parameters
    ----------
    engine : str
        The estimator's engine, such as ``"tmle"``, ``"ipsi"`` or ``"gcomp"``.
    data : LongitudinalData
        The prepared panel.
    known_nodes : iterable of str
        The declared factors, ``known_treatment@t`` or ``known_censoring@t``; other entries are
        ignored, so a key's qualifiers may be passed.
    ratio : str
        The route of a policy ratio, ``"density"`` or ``"classifier"``.
    bounds : tuple of float
        The resolved cumulative bound.
    row : str
        The matched row's id.

    Returns
    -------
    str or None
        The sentences of :func:`truncation_reason`, or ``None``.
    """
    from ._support_rows import STUDIED_G_BOUNDS

    if engine in ("gcomp", "parametric_gformula"):
        return None
    known = tuple(known_nodes)
    censoring_nodes = data.n_times if getattr(data, "censoring_names", None) else 0
    censoring = censoring_nodes - sum(node.startswith("known_censoring@") for node in known)
    known_treatment = {
        node.split("@", 1)[1] for node in known if node.startswith("known_treatment@")
    }
    treatment = sum(
        not data.is_held_node(time)
        and str(time) not in known_treatment
        and _bounded_node(data.node_kind(time), ratio)
        for time in range(1, data.n_times + 1)
    )
    if (censoring if engine == "ipsi" else treatment + censoring) <= 0:
        return None
    return truncation_reason(
        [(bounds, False)], None, studied=STUDIED_G_BOUNDS.get(row), longitudinal=True
    )


#: The opening of the text of the policy-map condition, which identifies it: the condition names
#: no roadmap item, since a study of the map, not a missing feature, would license it (X156-F8).
POLICY_MAP_OPENING: Final[str] = "The policy map is outside this row's studies: "

#: The advice the policy-map condition gives.
POLICY_MAP_ALTERNATIVE: Final[str] = (
    "Use only additive shifts and caps measured by the row, or choose a configuration whose "
    "row measured this policy. Every estimate in this fit reads experimental."
)

#: How the sentence names each kind of map.
_POLICY_MAP_NAMES: Final[Mapping[str, str]] = {
    "scale": "scale",
    "piecewise": "piecewise",
    "modified": "declared",
    "fitted": "fitted",
    "other": "non-shift",
}

#: What a row that fitted no map of a kind leaves unmeasured, by kind.
_POLICY_MAP_GAPS: Final[Mapping[str, str]] = {
    "scale": "the Jacobian term of its density ratio is not measured here",
    "piecewise": (
        "the code that sends each dose to its piece, and the Jacobian term of a scaled piece, "
        "are not measured here"
    ),
    "modified": (
        "the code that evaluates its declared pieces, inverses and derivatives is not measured here"
    ),
    "fitted": "the maps its fitting step returns are not measured here",
    "other": "the density ratio of its map is not measured here",
}


def policy_map_kind(policy: object) -> str:
    """The kind of map a declared policy applies, as a row's studies record it.

    Parameters
    ----------
    policy : object
        A declared policy.

    Returns
    -------
    str
        ``"shift"`` for a :class:`~cleverly.interventions.Shift` with any cap, a natural course
        (:func:`~cleverly.interventions.policy.is_identity_policy`) and a
        :class:`~cleverly.interventions.ModifiedPolicy` of identity pieces only, all of whose
        density ratios carry a Jacobian of one through the shift code; ``"fitted"`` for an
        unresolved :class:`~cleverly.interventions.FittedPolicy`; else ``"scale"``,
        ``"piecewise"``, ``"modified"`` or ``"other"``.

    Examples
    --------
    >>> from cleverly._support import policy_map_kind
    >>> from cleverly.interventions import Scale, Shift
    >>> policy_map_kind(Shift(0.5, cap=None)), policy_map_kind(Scale(1.2, cap=None))
    ('shift', 'scale')
    >>> policy_map_kind(Scale(1.0, cap=None))
    'shift'
    """
    from .interventions.fitted import FittedPolicy
    from .interventions.policy import (
        ModifiedPolicy,
        Piecewise,
        Scale,
        Shift,
        is_identity_policy,
    )

    if isinstance(policy, Shift) or is_identity_policy(policy):
        return "shift"
    if isinstance(policy, ModifiedPolicy):
        pieces = policy.pieces
        if (
            policy.randomizer is None
            and isinstance(pieces, tuple)
            and all(piece.is_identity for piece in pieces)
        ):
            return "shift"
        return "modified"
    if isinstance(policy, FittedPolicy):
        return "fitted"
    if isinstance(policy, Scale):
        return "scale"
    if isinstance(policy, Piecewise):
        return "piecewise"
    return "other"


def policy_map_reason(
    maps: Iterable[tuple[str, str]],
    studied: frozenset[str] | None,
    *,
    gaps: Sequence[str] = (),
    shift_row: str | None = None,
) -> str | None:
    """The sentence of the policy maps a row's studies never fitted, if any.

    A row whose studies fitted additive shifts only measured no Jacobian term and no branch
    code, so a scale, piecewise or declared policy on its composition is outside the evidence
    (X156-F8).

    Parameters
    ----------
    maps : iterable of (str, str)
        Each policy's subject, such as ``"the policy 'x1.2'"``, and its kind
        (:func:`policy_map_kind`).
    studied : frozenset of str or None
        The kinds the matched row's studies fitted, or ``None`` for an unrestricted row.
    gaps : sequence of str, default ()
        Unmeasured shift parameters and comparisons.
    shift_row : str or None, default None
        The row whose fixed shift pairs apply, if any.

    Returns
    -------
    str or None
        The sentence, or ``None`` when every map is studied.

    Examples
    --------
    >>> from cleverly._support import policy_map_reason
    >>> policy_map_reason([("the policy '+1'", "shift")], frozenset({"shift"})) is None
    True
    >>> policy_map_reason([("the policy 'x1.2'", "scale")], frozenset({"shift"}))[:28]
    'The policy map is outside th'
    """
    if studied is None:
        return None
    unstudied: dict[str, list[str]] = {}
    for subject, kind in maps:
        if kind not in studied and subject not in unstudied.setdefault(kind, []):
            unstudied[kind].append(subject)
    clauses = []
    for kind, subjects in unstudied.items():
        plural = len(subjects) > 1
        name = _POLICY_MAP_NAMES[kind]
        clauses.append(
            f"{' and '.join(subjects)} {'use' if plural else 'uses'} "
            f"{f'{name} maps' if plural else f'a {name} map'}, which no cell of them fitted, "
            f"so {_POLICY_MAP_GAPS[kind]}"
        )
    clauses.extend(gaps)
    if not clauses:
        return None
    advice = POLICY_MAP_ALTERNATIVE
    if shift_row is not None:
        from ._support_rows import measured_shifts

        advice = (
            f"{measured_shifts(shift_row)} Compare each shift only with the natural course. "
            f"{advice}"
        )
    return f"{POLICY_MAP_OPENING}{'; '.join(clauses)}. {advice}"


def is_policy_map_condition(condition: Refusal) -> bool:
    """Whether ``condition`` is the policy-map condition of :func:`policy_map_reason`.

    Parameters
    ----------
    condition : Refusal
        A group-A condition.

    Returns
    -------
    bool
        ``True`` for the policy-map condition.
    """
    return condition.condition.startswith(POLICY_MAP_OPENING)


def _with_policy_maps(classification: Classification, reason: str | None) -> Classification:
    """``classification`` with its policy-map condition replaced by one for ``reason``.

    A matched fit only: a fit with no row is experimental already.
    """
    from ._refusal import RefusalReason

    kept = tuple(c for c in classification.conditions if not is_policy_map_condition(c))
    if reason is not None and classification.row is not None:
        kept = (
            *kept,
            Refusal(RefusalReason.INFERENCE_GAP, reason, alternative=POLICY_MAP_ALTERNATIVE),
        )
    return replace(classification, conditions=kept)


def point_policy_maps(
    classification: Classification,
    policies: Sequence[object],
    resolved: Iterable[Sequence[Any]] = (),
    *,
    estimands: Sequence[str] = (),
    reference: str | None = None,
) -> Classification:
    """``classification`` with the policy-map condition of a point fit's policies.

    Before the nuisances a :class:`~cleverly.interventions.FittedPolicy` reads as
    ``"fitted"``. Once they exist, ``resolved`` holds each draw's
    :attr:`~cleverly.interventions.PolicySet.fold_policies`, and a fitted policy reads as the
    kinds of the maps it returned on each fold, so a fitting step that returns a scale map on a
    row that studied returned shifts meets the condition.

    Parameters
    ----------
    classification : Classification
        The point fit's classification.
    policies : sequence of object
        The declared policies, in their declared order.
    resolved : iterable of sequence, default ()
        Per draw, the maps each declared policy resolved to: ``None`` for a fixed policy, a
        map, or a tuple of fold maps.
    estimands : sequence of str, default ()
        Resolved targets. Only ``ate_policy`` emits differences against the reference.
    reference : str or None, default None
        The named reference policy, or the first declaration when omitted.

    Returns
    -------
    Classification
        The classification, with any earlier policy-map condition replaced.
    """
    from ._support_rows import STUDIED_POLICY_MAPS, STUDIED_SHIFT_PAIRS, shift_description
    from .interventions.fitted import FittedPolicy
    from .interventions.policy import Shift
    from .targets.base import parameter_stem

    if classification.row is None:
        return _with_policy_maps(classification, None)
    row_id = classification.row.id
    studied = STUDIED_POLICY_MAPS.get(row_id)
    pairs = STUDIED_SHIFT_PAIRS.get(row_id) if studied is not None else None
    draws = [tuple(entry) for entry in resolved]
    maps: list[tuple[str, str]] = []
    gaps: list[str] = []
    roles: dict[str, str] = {}
    for index, policy in enumerate(policies):
        name = str(getattr(policy, "name", "")) or type(policy).__name__
        subject = f"the policy {name!r}"
        kind = policy_map_kind(policy)
        returned = [draw[index] for draw in draws if index < len(draw) and draw[index] is not None]
        if isinstance(policy, FittedPolicy) and returned:
            for entry in returned:
                for fold_map in entry if isinstance(entry, tuple) else (entry,):
                    maps.append((subject, policy_map_kind(fold_map)))
            if pairs is not None:
                # A fitted shift is not a fixed declaration, even when every fold agrees.
                maps.append((subject, kind))
        else:
            maps.append((subject, kind))
        if pairs is None:
            continue

        # The only non-Shift maps that read as shifts are identities, including declarations
        # with deterministic identity pieces. Other kinds already have their own diagnostics.
        if kind != "shift":
            roles[name] = "unmeasured"
        elif not isinstance(policy, Shift) or policy.delta == 0:
            roles[name] = "natural"
        elif (policy.delta, policy.cap) in pairs:
            roles[name] = "active"
        else:
            roles[name] = "unmeasured"
            gaps.append(f"{subject} shifts by {shift_description(policy.delta, policy.cap)}")

    if roles and any(parameter_stem(stem) == "ate_policy" for stem in estimands):
        # Like TMLE._reference_policy, use the first declaration unless a name was supplied.
        ref = next(iter(roles)) if reference is None else str(reference)
        for name, role in roles.items():
            if name != ref and {role, roles.get(ref)} != {"natural", "active"}:
                gaps.append(f"the comparison {name!r} vs {ref!r} was not measured")
    reason = policy_map_reason(maps, studied, gaps=gaps, shift_row=row_id if pairs else None)
    return _with_policy_maps(classification, reason)


def _t21_grid_reason(core: int | None, realized: int | None) -> str | None:
    """Read the intact quantile core, independently of the number of tail bins."""
    from ._support_rows import T21_PRIMARY_BINS, T21_PROPERTY_BINS

    if core is None or realized is None:
        reason = "The fitted density core grid is unknown."
    elif realized < core:
        reason = "The fitted density lost core bins to tied quantiles."
    elif core in (T21_PRIMARY_BINS, T21_PROPERTY_BINS):
        return None
    else:
        reason = f"T21 used {core} core bins in this fit."
    return (
        f"{reason} Primary evidence requires 320 core bins. At 20 core bins only the "
        "+0.5 shift with cap 3 versus natural course has interval calibration with "
        "both nuisances correct."
    )


def _shift_maps_match(policy_set: Any, records: tuple[_PolicyMap, ...]) -> bool:
    """Verify each declaration against the corresponding cached arm in array order."""
    names = tuple(record.name for record in records)
    return (
        bool(names)
        and len(set(names)) == len(names)
        and getattr(policy_set, "names", None) == names
        and getattr(policy_set, "_map_records", None) == records
    )


def _shift_reference(policy_set: Any) -> str | None:
    """Decode the cached zero-based reference without falling back to a declaration."""
    names = getattr(policy_set, "names", None)
    code = getattr(policy_set, "reference", None)
    if (
        not isinstance(names, tuple)
        or isinstance(code, bool)
        or not isinstance(code, (int, float, np.integer, np.floating))
        or not 0 <= code < len(names)
        or code != int(code)
    ):
        return None
    name = names[int(code)]
    return name if isinstance(name, str) and names.count(name) == 1 else None


def _t21_grid(draws: Sequence[Any]) -> tuple[int | None, int | None]:
    """Require a complete and consistent diagnostic across draws."""
    grid = None
    for draw in draws:
        diagnostics = getattr(draw, "diagnostics", None)
        density = diagnostics.get("density") if isinstance(diagnostics, Mapping) else None
        counts = []
        for key in ("core_bins", "realized_core_bins", "n_bins"):
            count = getattr(density, key, None)
            if not isinstance(count, (int, np.integer)) or count < 2:
                return None, None
            counts.append(int(count))
        core, realized, total = counts
        if realized > min(core, total) or (grid is not None and grid != counts):
            return None, None
        grid = counts
    return (None, None) if grid is None else (grid[0], grid[1])


def _shift_support(
    classification: Classification,
    policies: Sequence[object],
    estimands: Sequence[str],
    reference: str | None,
    core: int | None,
    realized: int | None,
    draws: Sequence[Any] | None = None,
) -> Classification:
    """Check the matched shift row. Fitted draws replace all provisional readings."""
    from ._support_rows import T21_PROPERTY_BINS, T21_PROPERTY_SHIFT
    from .interventions.policy import _policy_records
    from .targets.base import parameter_name, parameter_stem

    records = _policy_records(policies)
    gaps = []
    assert classification.row is not None
    known = classification.row.id == "T21"
    reason = _t21_grid_reason(core, realized) if known else None
    if reason is not None:
        gaps.append(reason)
    if draws is None:
        if reference is None and records:
            reference = records[0].name
    else:
        sets = [getattr(draw, "policies", None) for draw in draws]
        # Row lookup reads the receiver. Verify the corresponding axes of the
        # cached fit before letting either row license its predictions.
        for draw, policy_set in zip(draws, sets, strict=True):
            route = getattr(policy_set, "_density_route", None)
            single = getattr(getattr(draw, "folds", None), "is_single", None)
            split_matches = isinstance(single, (bool, np.bool_)) and bool(single) == known
            if known:
                if (
                    not isinstance(route, tuple)
                    or len(route) != 3
                    or route[:2] != ("known", ("in_sample",))
                    or not split_matches
                ):
                    gaps.append("T21 requires a known density fitted in sample.")
                    break
            else:
                diagnostics = getattr(draw, "diagnostics", None)
                density = diagnostics.get("density") if isinstance(diagnostics, Mapping) else None
                if (
                    route != ("learned", ("stacked",), 40)
                    or not split_matches
                    or getattr(density, "core_bins", None) != 40
                ):
                    gaps.append(
                        "This row requires a stacked learned density fitted with an "
                        "explicit 40-bin setting."
                    )
                    break
        if not sets or not all(_shift_maps_match(s, records) for s in sets):
            gaps.append("The fitted policies could not be verified against the request.")
        references = {_shift_reference(s) for s in sets}
        reference = references.pop() if len(references) == 1 else None
        if reference is None:
            gaps.append(
                "The fitted policy reference is missing, invalid or inconsistent across draws."
            )

    # A receiver can ask for different targets. Rebuild the whole-fit comparison veto
    # even for fixed policies, using only the reference that targeting actually reads.
    classification = point_policy_maps(
        classification,
        policies,
        estimands=estimands if reference is not None else (),
        reference=reference,
    )
    targets = None
    if known and core == T21_PROPERTY_BINS and reason is None:
        eligible = set()
        if any(parameter_stem(stem) == "ate_policy" for stem in estimands):
            ref = next((r for r in records if r.name == reference), None)
            if ref is not None:
                for arm in records:
                    if (ref.role == "natural" and arm.pair == T21_PROPERTY_SHIFT) or (
                        arm.role == "natural" and ref.pair == T21_PROPERTY_SHIFT
                    ):
                        eligible.add(parameter_name("ate_policy", arm=arm.name, versus=ref.name))
        targets = frozenset(eligible)
    return replace(classification, density_gaps=tuple(gaps), t21_targets=targets)


def _declines_fold_covariance(estimator: Any, scheme: str) -> bool:
    """Whether the declaration alone leaves out the covariance between folds of a learned rule.

    :func:`resolved_fold_covariance` reads what only the fitted nuisances can tell.
    """
    if scheme == "longitudinal":
        from .longitudinal.learned import learned_regimen_in

        regimen = learned_regimen_in(estimator.regimens)
        return regimen is not None and (not regimen.fold_covariance or estimator.n_folds < 3)
    rule = getattr(estimator, "learned_rule", None)
    if rule is None or scheme == "in_sample":
        return False
    return not rule.fold_covariance or (estimator.split_plan is None and estimator.n_folds < 3)


def resolved_fold_covariance(
    classification: Classification | None, nuisances: Iterable[Any]
) -> Classification | None:
    """``classification`` with :data:`NO_FOLD_COVARIANCE` when the fit holds no pair rules.

    A learned-rule fit classifies before its rules are fitted, and calls this once the nuisances
    exist.

    Parameters
    ----------
    classification : Classification or None
        The fit's classification.
    nuisances : iterable of NuisanceEstimates
        The fit's nuisances, one per draw.

    Returns
    -------
    Classification or None
        The classification, or ``None``.
    """
    if (
        classification is None
        or not classification.key.family & {LEARNED_RULE_FAMILY, OPTIMAL_RULE_FAMILY, "learned"}
        or "in_sample" in classification.key.splitting
        or NO_FOLD_COVARIANCE in classification.key.qualifiers
        or (
            all(fit.folds is not None for fit in nuisances)
            if "learned" in classification.key.family
            else all(
                getattr(nuisance.regimes, "pair_rules", None) is not None for nuisance in nuisances
            )
        )
    ):
        return classification
    key = replace(
        classification.key,
        qualifiers=classification.key.qualifiers | {NO_FOLD_COVARIANCE},
    )
    matched = classify_key(key, classification.learners, classification.conditions)
    return replace(classification, key=key, row=matched.row, nearest=matched.nearest)


def resolved_policy_maps(
    classification: Classification | None,
    estimator: Any,
    nuisances: Iterable[Any],
    estimands: Sequence[str],
) -> Classification | None:
    """``classification`` with each fitted policy read as the maps its nuisances resolved.

    A point fit classifies before its policies are fitted, and calls this once the nuisances
    exist (:func:`point_policy_maps`). Both shift rows also verify fixed maps, the cached
    reference, the density route, splitting and the fitted grid. Elsewhere a fit that declares no
    :class:`~cleverly.interventions.FittedPolicy` is returned as it is.

    Parameters
    ----------
    classification : Classification or None
        The fit's classification.
    estimator : TMLE
        The estimator, whose ``policies`` are read.
    nuisances : iterable of NuisanceEstimates
        The fit's nuisances, one per draw.
    estimands : sequence of str
        Resolved targets for this fit or retarget.

    Returns
    -------
    Classification or None
        The classification, or ``None``.
    """
    from .interventions.fitted import FittedPolicy

    policies = tuple(getattr(estimator, "policies", None) or ())
    if (
        classification is not None
        and classification.row is not None
        and classification.row.id in ("T21", "T-point-shift-learned-density")
    ):
        draws = tuple(nuisances)
        grid = _t21_grid(draws) if classification.row.id == "T21" else (None, None)
        return _shift_support(classification, policies, estimands, None, *grid, draws)
    if classification is None or not any(isinstance(p, FittedPolicy) for p in policies):
        return classification
    resolved = [
        getattr(getattr(nuisance, "policies", None), "fold_policies", ()) for nuisance in nuisances
    ]
    return point_policy_maps(
        classification,
        policies,
        resolved,
        estimands=estimands,
        reference=getattr(estimator, "reference", None),
    )


def _unstudied_tuner(
    tuning: Any, fold_average: bool, studied: frozenset[tuple[str, str]] | None
) -> str | None:
    """The clause of a tuned cap whose tuner no cell of the row fitted at that target, if any.

    A dose quantile and a quantile regression have different influence functions, so a cell of
    one says nothing about the other at the population target. ``studied`` holds the
    ``(target, tuner)`` pairs of the row, or is ``None`` for an unrestricted row.
    """
    from .interventions.tuning import DoseQuantile

    target = "fold_average" if fold_average else "population"
    tuner = "quantile" if isinstance(tuning.fitted.tuner, DoseQuantile) else "regression"
    if studied is None or (target, tuner) in studied:
        return None
    named = "a dose quantile" if tuner == "quantile" else "a quantile regression"
    return (
        f"tunes its cap with {named} for the {target.replace('_', '-')} target, which no cell "
        "of them fitted"
    )


def longitudinal_policy_maps(
    classification: Classification, plans: Iterable[Any]
) -> Classification:
    """``classification`` with the policy-map condition of a longitudinal fit's regimens.

    Every policy node of every plan is read. A
    :class:`~cleverly.interventions.FittedPolicy` node reads as the maps the plan's folds
    returned, which the plans hold before any learner runs, so a fitting step that returns a
    scale map on a row that studied returned shifts meets the condition.

    Parameters
    ----------
    classification : Classification
        The fit's classification.
    plans : iterable of Plan
        The resolved plans, each with ``regimen`` and ``fold_plans``.

    Returns
    -------
    Classification
        The classification, with any earlier policy-map condition replaced.
    """
    from ._support_rows import STUDIED_POLICY_MAPS, STUDIED_TUNERS
    from .interventions.fitted import FittedPolicy
    from .interventions.policy import (
        JointPolicy,
        ModifiedPolicy,
        Piecewise,
        RiskRatioTilt,
        Scale,
        Shift,
    )

    if classification.row is None:
        return _with_policy_maps(classification, None)
    kinds = (Shift, Scale, Piecewise, ModifiedPolicy, FittedPolicy, JointPolicy, RiskRatioTilt)
    row_id = classification.row.id
    tuners = STUDIED_TUNERS.get(row_id)
    maps: list[tuple[str, str]] = []
    gaps: list[str] = []
    for plan in plans:
        regimen = getattr(plan, "regimen", None)
        subject = f"the regimen {str(getattr(regimen, 'label', ''))!r}"
        folds = tuple(getattr(plan, "fold_plans", ()) or ())
        # A tuned component of a mixed node is a part of its policy, which is read whole.
        tunings = {
            item.time: item for item in getattr(plan, "tuning", ()) or () if item.component is None
        }
        for position, node in enumerate(getattr(regimen, "plan", ()) or ()):
            if not isinstance(node, kinds):
                continue
            tuning = tunings.get(position + 1)
            if tuning is not None:
                # The resolved cap of a linear quantile regression is a declared map of the
                # covariates, but its density ratio is the shift's. The declared policy says
                # which map it is, and its tuner is checked by itself.
                maps.append((subject, policy_map_kind(tuning.policy)))
                gap = _unstudied_tuner(tuning, bool(plan.fold_average), tuners)
                if gap is not None and f"{subject} {gap}" not in gaps:
                    gaps.append(f"{subject} {gap}")
                continue
            returned = [
                fold.regimen.plan[position]
                for fold in folds
                if position < len(getattr(fold.regimen, "plan", ()))
            ]
            if isinstance(node, FittedPolicy) and returned:
                maps.extend((subject, policy_map_kind(fold_map)) for fold_map in returned)
            else:
                maps.append((subject, policy_map_kind(node)))
    reason = policy_map_reason(maps, STUDIED_POLICY_MAPS.get(row_id), gaps=gaps)
    return _with_policy_maps(classification, reason)


@under_width
def experimental_for(support: Support, sentence: str) -> Support:
    """``support`` made experimental by one condition of the fit, found after classification.

    Parameters
    ----------
    support : Support
        The estimate's record.
    sentence : str
        The sentence :func:`support_for` adds for the condition.

    Returns
    -------
    Support
        The experimental record. The opening of a supported record ("Row ... covers this
        configuration.") no longer holds, so only its standing conditions stay.
    """
    reason = (
        " ".join([sentence, *support_conditions(support.reason)])
        if support.label == "supported"
        else f"{support.reason} {sentence}"
    )
    before = support.row_record
    return replace(
        support,
        label="experimental",
        reason=reason,
        row_record=None if before is None else experimental_for(before, sentence),
    )


def _row_of(record: Support) -> SupportRow | None:
    """The registered row of a record, or ``None``."""
    if record.row is None:
        return None
    return next((row for row in registered_rows() if row.id == record.row), None)


def declares_targets(record: Support) -> bool:
    """Whether the row of a record declares the targets its studies measured.

    Parameters
    ----------
    record : Support
        The support of an estimate.

    Returns
    -------
    bool
        ``True`` when :func:`qualify_target` checks the target of an estimate of that row.
    """
    row = _row_of(record)
    return row is not None and row.targets is not None


def before_target_check(support: Support) -> Support:
    """The record an estimate held before :func:`qualify_target` read its target.

    A restricted mean and a ratio have cells of their own, so their label combines these
    records of their inputs and then checks their own target.

    Parameters
    ----------
    support : Support
        The support of an estimate.

    Returns
    -------
    Support
        :attr:`Support.row_record`, or ``support`` when the target check did not change it. It
        holds the width of ``support`` for the next step, and no sentence of it.
    """
    record = without_width(support)
    record = record if record.row_record is None else record.row_record
    layer = support.width
    return record if layer is None else replace(record, width=replace(layer, base=None))


def kept_conditions(record: Support) -> tuple[str, ...]:
    """The sentences a supported record states whatever its target: outcome, cluster and rate.

    Parameters
    ----------
    record : Support
        A supported record.

    Returns
    -------
    tuple of str
        The conditions to repeat when a check replaces the record's reason.
    """
    rate = tuple(sentence for sentence in _RATE_CONDITIONS if sentence in record.reason)
    return (*support_conditions(record.reason), *rate)


@under_width
def qualify_target(record: Support, target: Target | None, interval: TargetInterval) -> Support:
    """``record``, experimental when its row declares its targets and ``target`` is not one.

    A calibrated difference says nothing about either level, because an error common to both
    arms cancels in it, and a cell at one visit says nothing about another. So a supported
    record keeps its label only where a study of its row scored the estimate's own target.

    Parameters
    ----------
    record : Support
        The support of the estimate from its fit's classification.
    target : Target or None
        What the estimate estimates, or ``None`` for a quantity no row can declare, such as an
        arbitrary contrast.
    interval : {"wald", "policy", "percentile", "bca", "point"}
        The interval the record describes, ``"point"`` when the estimate shows none.

    Returns
    -------
    Support
        ``record`` when it is experimental already, when its row declares no targets, or when a
        declared target covers ``target``. Otherwise an experimental record of the same row
        that names what the row measured and keeps ``record`` as :attr:`Support.row_record`.
    """
    if record.label != "supported":
        return record
    row = _row_of(record)
    if row is None or row.targets is None:
        return record
    if _is_measured(row, target, interval):
        return record
    return _unmeasured(record, _unmeasured_target_reason(row, interval))


def _is_measured(row: SupportRow, target: Target | None, interval: TargetInterval) -> bool:
    """Whether a declared target of ``row`` covers ``target``."""
    return target is not None and any(item.covers(target, interval) for item in row.targets or ())


def _unmeasured(record: Support, reason: str) -> Support:
    """A supported ``record`` made experimental by the target ``reason``."""
    return Support(
        "experimental",
        " ".join([reason, *kept_conditions(record)]),
        row=record.row,
        limits=record.limits,
        row_record=record,
    )


@under_width
def _qualify_point(
    record: Support,
    row: SupportRow,
    target: Target | None,
    interval: TargetInterval,
    arms: ArmTargets | None,
    advice: str = "",
) -> Support:
    """``record`` with the target reason first where the point ``row`` did not measure ``target``.

    An experimental record keeps its own reasons and evidence after the new one, so a sparse
    arm and an unmeasured target are both named. The reason is added once.
    """
    if _is_measured(row, target, interval):
        return record
    reason = _unmeasured_target_reason(row, interval, {} if arms is None else arms.labels)
    if record.label == "supported":
        return _unmeasured(record, f"{reason}{advice}")
    if reason in record.reason:
        return replace(record, reason=record.reason.replace(reason, f"{reason}{advice}", 1))
    return replace(record, reason=f"{reason}{advice} {record.reason}", row_record=record)


def custom_contrast_reason(row: SupportRow) -> str:
    """What the reason of a custom contrast adds on a point row that declares its targets.

    Parameters
    ----------
    row : SupportRow
        A point row whose :attr:`SupportRow.targets` is not ``None``.

    Returns
    -------
    str
        The advice, which names a ratio only where a study of the row scored one.
    """
    ratio = any(item.statistic in ("risk_ratio", "odds_ratio") for item in row.targets or ())
    named = "the average treatment effect or a ratio" if ratio else "the average treatment effect"
    return f"No study scores a custom contrast. Request {named} by name to read its own evidence."


def qualify_derived(
    record: Support,
    parents: Iterable[Support],
    target: Target | None,
    interval: TargetInterval,
    arms: ArmTargets,
) -> Support:
    """The support of a function of a point fit's estimates, checked for its own target.

    A combined record of experimental inputs names no row (:func:`combine_support`), so the
    declaring row is read from the inputs.

    Parameters
    ----------
    record : Support
        The combined record. A caller that knows the target combines the inputs' records
        before their target check (:func:`before_target_check`).
    parents : iterable of Support
        The support of each input estimate.
    target : Target or None
        What the derived estimate estimates, or ``None`` for an arbitrary function, whose reason
        then says to request a named effect (:func:`custom_contrast_reason`).
    interval : {"wald", "percentile", "bca", "point"}
        The interval it shows, ``"point"`` when it shows none.
    arms : ArmTargets
        The labels of the fit's arms (:func:`arm_targets`).

    Returns
    -------
    Support
        ``record`` when no input names a point row that declares its targets, or when that row
        measured ``target``. Otherwise an experimental record that names what it measured.
    """
    rows = (_row_of(parent) for parent in parents)
    row = next(
        (row for row in rows if row and row.targets is not None and row.key.kind == "point"), None
    )
    if row is None:
        return record
    advice = "" if target is not None else f" {custom_contrast_reason(row)}"
    return _qualify_point(record, row, target, interval, arms, advice)


def unchecked_derived(record: Support, parents: Sequence[Support]) -> Support:
    """The support of a function of estimates whose target no caller checks.

    The functions of :mod:`cleverly.inference.results`, such as
    :func:`~cleverly.inference.results.smooth_contrast`, see estimates and not their fit, so a
    direct call cannot name what it estimates. The result methods can, and check it.

    Parameters
    ----------
    record : Support
        The combined record.
    parents : sequence of Support
        The support of each input estimate.

    Returns
    -------
    Support
        ``record`` when no input names a row that declares its targets. Otherwise an
        experimental record that names what the row measured, a point arm by its code.
    """
    rows = (_row_of(parent) for parent in parents)
    row = next((row for row in rows if row is not None and row.targets is not None), None)
    if row is None:
        return record
    if row.key.kind == "point":
        return _qualify_point(record, row, None, "wald", None, f" {custom_contrast_reason(row)}")
    return qualify_target(record, None, "wald")


def _listed(items: Sequence[str]) -> str:
    """``items`` as one phrase: ``"a"``, ``"a and b"``, ``"a, b and c"``."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


_NODE_NAMES: Final[Mapping[str, str]] = {
    "rule": "the studied rule",
    "natural": "the natural course",
    "stochastic": "the studied stochastic policy",
    "mtp": "the studied modified treatment policy",
    "learned": "the fit's own learned regimen",
    "tuned": "the policy with a tuned cap",
    "tuned_fold_average": "the fold average of the policy with a tuned cap",
    "fitted_fold_average": "the fold average of the fitted policy",
    "dose": "the studied fixed dose",
    "dose_rule": "the studied dose rule",
}


def _regimen_text(regimen: Descriptor) -> str:
    """A descriptor in the words of a reason."""
    if isinstance(regimen, tuple):
        nodes = (f"arm {node}" if node.isdigit() else _regimen_text(node) for node in regimen)
        return f"the plan ({', then '.join(nodes)})"
    if regimen.isdigit():
        return f"static arm {regimen}"
    if regimen.startswith("dose="):
        return f"dose {regimen.removeprefix('dose=')}"
    if regimen.startswith("x"):
        return f"the odds tilt {regimen}"
    if regimen.startswith("separable("):
        levels = regimen.removeprefix("separable(").partition(";")[0]
        return f"the separable arm ({levels.replace(',', ', ')})"
    if regimen.startswith("rr"):
        return f"the risk-ratio tilt {regimen.removeprefix('rr')}"
    return _NODE_NAMES[regimen]


def _regimens_text(regimens: Sequence[Descriptor]) -> str:
    """Several descriptors as one phrase, the static arms together."""
    codes = [item for item in regimens if isinstance(item, str) and item.isdigit()]
    parts = [_regimen_text(item) for item in regimens if item not in codes]
    if codes:
        parts.insert(0, f"static arm{'s' if len(codes) > 1 else ''} {_listed(codes)}")
    return _listed(parts)


_RATIO_NAMES: Final[Mapping[str, str]] = {
    "risk_ratio": "risk ratio",
    "survival_ratio": "survival ratio",
    "odds_ratio": "odds ratio",
}


def _arm_text(code: Descriptor, labels: Mapping[str, str]) -> str:
    """An arm by the label the user gave it, quoted, or by its code when no label is known."""
    label = labels.get(str(code))
    return f"code {code}" if label is None else json.dumps(label, ensure_ascii=False)


def _arm_targets_text(targets: Sequence[MeasuredTarget], labels: Mapping[str, str]) -> list[str]:
    """What a point row's ``targets`` name, one phrase per statistic."""
    groups: dict[str, list[tuple[str, ...]]] = {}
    for item in targets:
        arms = tuple(_arm_text(code, labels) for code in item.regimens)
        groups.setdefault(item.statistic, []).append(arms)
    texts = []
    for statistic, members in groups.items():
        plural = "s" if len(members) > 1 else ""
        if statistic == "level":
            texts.append(f"the mean{plural} under arm{plural} {_listed([a for (a,) in members])}")
            continue
        name = "difference" if statistic == "difference" else _RATIO_NAMES[statistic]
        pairs = [f"{first} and {second}" for first, second in members]
        text = f"the {name}{plural} between arms {pairs[0]}"
        texts.append("".join([text, *(f", and between arms {pair}" for pair in pairs[1:])]))
    return texts


def _targets_text(targets: Sequence[MeasuredTarget], *, competing: bool) -> list[str]:
    """What ``targets`` name, one phrase per statistic, reference, cause set and visit range."""
    groups: dict[tuple[Any, ...], list[Descriptor]] = {}
    for item in targets:
        assert item.visits is not None  # a longitudinal row declares its visits
        groups.setdefault((item.statistic, item.regimens[1:], item.causes, item.visits), []).append(
            item.regimens[0]
        )
    texts = []
    for (statistic, reference, causes, (first, last)), regimens in groups.items():
        if statistic == "level":
            text = f"the level{'s' if len(regimens) > 1 else ''} of {_regimens_text(regimens)}"
        elif statistic == "difference" and len(regimens) > 1:
            text = f"the differences of {_regimens_text(regimens)} from "
            text += _regimen_text(reference[0])
        else:
            name = "difference" if statistic == "difference" else _RATIO_NAMES[statistic]
            pair = (*regimens, *reference)
            codes = all(isinstance(item, str) and item.isdigit() for item in pair)
            text = f"the {name} between "
            text += _regimens_text(pair) if codes else _listed([_regimen_text(i) for i in pair])
        if competing:
            ordinals = [
                ("first", "second")[cause] if cause < 2 else str(cause + 1) for cause in causes
            ]
            text += f" for the {_listed(ordinals)} cause{'s' if len(ordinals) > 1 else ''}"
        joint = "and" if last == first + 1 else "to"
        text += f" at visit {first}" if first == last else f" at visits {first} {joint} {last}"
        texts.append(text)
    return texts


_INTERVAL_NOUNS: Final[Mapping[str, str]] = {
    "percentile": "percentile",
    "bca": "BCa bootstrap",
    "wald": "Wald",
    "policy": "policy-weighted",
}


def _unmeasured_target_reason(
    row: SupportRow, interval: TargetInterval, labels: Mapping[str, str] | None = None
) -> str:
    """The one sentence of a row's estimates whose target its studies did not measure.

    ``labels`` holds the user's label of each arm code, which the sentence of a point row
    quotes.
    """
    assert row.targets is not None
    scored = [item for item in row.targets if interval in ("point", item.interval)]
    if row.key.kind == "point":
        texts = _arm_targets_text(scored, labels or {})
    else:
        texts = _targets_text(scored, competing="competing" in row.key.family)
        texts += _restricted_texts(row.id, interval)
    intervals = {item.interval for item in row.targets}
    noun = _INTERVAL_NOUNS.get(interval)
    scope = f"the {noun} interval of " if noun and intervals - {interval} else ""
    if not texts:
        return f"Row {row.id} did not measure {scope}this estimate."
    return f"Row {row.id} measured {scope}only {_joined_phrases(texts)}, not this estimate."


def _restricted_texts(row_id: str, interval: TargetInterval) -> list[str]:
    """The restricted means a row calibrated, which its declared targets leave out."""
    from ._support_rows import RESTRICTED_CALIBRATIONS

    arms = dict.fromkeys(
        cell.arms
        for (row, kind, _), cell in RESTRICTED_CALIBRATIONS.items()
        if row == row_id and interval in ("point", kind)
    )
    return [
        f"the restricted mean of static arm {pair[0]}"
        if len(pair) == 1
        else f"the restricted mean difference between static arms {pair[0]} and {pair[1]}"
        for pair in arms
    ]


def _joined_phrases(texts: Sequence[str]) -> str:
    """Phrases that hold ``and`` themselves, joined with semicolons when there are several."""
    return _listed(texts) if len(texts) < 3 else f"{'; '.join(texts[:-1])}; and {texts[-1]}"


@under_width
def replay_support(support: Support, reason: str | None, floor: str | None = None) -> Support:
    """The support of an estimate replayed at another bound, from the fitted estimate's.

    A replay keeps the fit's support record, with the truncation sentence of the bound it
    replays: a sentence of the fit's own bound is replaced. A replay at a covered bound of a fit
    that read experimental for its bound keeps the fit's record, since nothing else in the
    replay reads the other conditions of the label.

    Parameters
    ----------
    support : Support
        The fitted estimate's support.
    reason : str or None
        The sentences of :func:`truncation_reason` at the replayed bound, or ``None``.
    floor : str or None
        The sentence of :func:`few_event_reason` for the replayed solves, or ``None``.  The
        replay keeps the fit's own sentence, as it keeps the other conditions.

    Returns
    -------
    Support
        The replay's support.
    """
    if support.row is None or (reason is None and floor is None):
        return support
    if support.row_record is not None:
        # The record before the target check is replayed too, so nothing built from it regains
        # support past the bound.
        return replace(
            replay_support(replace(support, row_record=None), reason, floor),
            row_record=replay_support(support.row_record, reason, floor),
        )
    if support.label == "supported":
        return Support(
            "experimental",
            _joined_reasons([text for text in (reason, floor) if text is not None], [support]),
            (),
            row=support.row,
            limits=support.limits,
        )
    # The sentence is replaced where it stands, so a replay at the fitted bound reproduces the
    # fitted record exactly, trailing reasons included.
    pattern = (
        re.escape(TRUNCATION_OPENING)
        + ".*?(?:"
        + re.escape(TRUNCATION_ALTERNATIVE)
        + "|"
        + re.escape(TRUNCATION_LONGITUDINAL_ALTERNATIVE)
        + ")"
    )
    before, bound, after = support.reason, "", ""
    if (found := re.search(pattern, support.reason)) is not None:
        before, bound = support.reason[: found.start()], found.group()
        after = support.reason[found.end() :]
    elif found := re.search(f"{FLOOR_OPENING}|{SEPARATION_OPENING}", support.reason):
        # A fit states its bound before its floor and its separation.
        at = found.start()
        before, after = support.reason[:at], support.reason[at:]
    parts = [before, bound if reason is None else reason]
    if floor is not None and FLOOR_OPENING not in support.reason:
        parts.append(floor if floor.endswith(".") else f"{floor}.")
    text = " ".join(part.strip() for part in (*parts, after) if part.strip())
    return Support("experimental", text, support.evidence, row=support.row, limits=support.limits)


def _derivative_estimands(estimator: Any, data: Any, estimands: Sequence[str]) -> frozenset[str]:
    """Resolve the measured direction on the native arm axis before rendering the request."""
    from .targets.base import arm_alias

    if estimator._axis != "arm" or tuple(estimands).count("ate") != 1:
        return frozenset()
    codes = data.arm_codes
    reference = estimator._reference_arm(data)
    if reference is None or len(codes) not in (2, 3) or reference != codes[0]:
        return frozenset()
    labels = [data.arm_label(code) for code in codes]
    if len(set(map(str, labels))) != len(codes) or any(label is None for label in labels):
        return frozenset()
    name = arm_alias("ate", arm=labels[1], versus=labels[0], collapse=len(codes) == 2)
    return frozenset({name})


def classify(
    estimator: Any,
    data: Any,
    estimands: Sequence[str],
    conditions: Sequence[Refusal] = (),
    *,
    g_bounds: tuple[float, float] | None = None,
    g_bounds_conditional: tuple[float, float] | None = None,
    nuisance_bound: float | None = None,
    fits_outcome: bool | None = None,
) -> Classification:
    """Classify a point-treatment fit before any learner runs.

    A fit whose estimate divides by an estimated probability truncated at a fixed bound
    narrower than every covered bound meets the truncation condition
    (:func:`point_truncation`). An incoming truncation condition is replaced, so a caller that
    passes back a fit's saved conditions with another bound reads that bound. A floor on the
    missingness and intermediate mechanisms above the studied one meets the floor condition
    (:func:`point_nuisance_floor`) the same way. The policy-map condition is also replaced
    (:func:`point_policy_maps`). It checks map kinds and, on the two fixed shift grids,
    the shift and cap of each policy and each requested comparison. A
    :class:`~cleverly.interventions.FittedPolicy` reads as declared until the nuisances
    resolve it (:func:`resolved_policy_maps`). The width of an in-sample outcome regression is
    read again on every call (:func:`~cleverly._design_width.design_width`), so a retarget, a
    replay and a loaded result carry it.

    Parameters
    ----------
    estimator : TMLE
        The estimator. It is read and never modified.
    data : CausalData
        The prepared data.
    estimands : sequence of str
        The resolved estimand names.
    conditions : sequence of Refusal, default ()
        The group-A conditions the fit meets.
    g_bounds : tuple of float or None, default None
        The mean-family pair the fit targets, or ``None`` for the estimator's own.
    g_bounds_conditional : tuple of float or None, default None
        The ATT/ATC pair the fit targets, or ``None`` for the estimator's own.
    nuisance_bound : float or None, default None
        The missingness and intermediate floor the fit targets, or ``None`` for the
        estimator's own.
    fits_outcome : bool or None, default None
        Whether a retarget uses fitted outcome regressions. Omit for an initial fit.

    Returns
    -------
    Classification
        The row or the nearest row, with the key and the conditions.
    """
    key, learners = point_key(estimator, data, estimands, fits_outcome=fits_outcome)
    bounds = {"g_bounds": g_bounds, "g_bounds_conditional": g_bounds_conditional}
    shipped = _analytic_riesz_twin(key)
    if shipped is not None:
        # The analytic Riesz fit computes the shipped TMLE's arrays (T-PAR-P, T-PAR-PW), so it
        # takes the row of that TMLE fit's key and keeps its own key.
        classification = replace(classify_key(shipped, learners, conditions), key=key)
    else:
        classification = classify_key(key, learners, conditions)
    if (
        classification.row is None
        and key.engine[:2] == ("collaborative_tmle", "derivative")
        and key.treatment == ("binary",)
        and key.family == {"P1", "P2"}
        and estimator._axis == "arm"
        and "ate" in estimands
        and set(estimands) <= {"ate", "ey", "ey1", "ey0", "rr", "or"}
    ):
        # A ratio alongside the binary ATE does not change the studied ATE fit.
        projected = classify_key(replace(key, family=frozenset({"P1"})), learners, conditions)
        if projected.row is not None and projected.row.derivative_target == "binary":
            classification = replace(projected, key=key)
    if classification.row is not None and classification.row.derivative_target is not None:
        # Labels and direction vary between fits sharing a cached key.
        classification = replace(
            classification, derivative_estimands=_derivative_estimands(estimator, data, estimands)
        )
    if key.weighting == "case_control" and key.treatment == ("binary",):
        from .targets.base import parameter_name

        aliases = {
            parameter_name("ey", arm=data.arm_label(code)): f"ey{int(code)}"
            for code in data.arm_codes
        }
        classification = replace(classification, arm_aliases=aliases)
    if hasattr(estimator, "_arm_decision"):
        decision = estimator._arm_decision(data)
        if decision is not None and not decision.declared and decision.notice:
            classification = replace(classification, flexible_estimated=decision.notice)
    classification = point_truncation(classification, estimator, data, estimands, **bounds)
    classification = point_nuisance_floor(
        classification, estimator, data, nuisance_bound=nuisance_bound
    )
    classification = replace(
        classification,
        design_width=design_width(
            estimator,
            data,
            estimands,
            row=None if classification.row is None else classification.row.id,
            fits_outcome=fits_outcome,
        ),
    )
    policies = tuple(getattr(estimator, "policies", None) or ())
    if classification.row is not None and classification.row.id == "T21":
        from .learners.density import default_density_bins

        core = getattr(estimator, "density_bins", None)
        if core is None:
            size = data.n
            if _resolved_ratio(estimator, data) == "density" and np.any(data.weights == 0):
                size = int(np.sum((data.weights > 0) & ~np.isin(data.treatment, data.dose_atoms)))
            core = default_density_bins(size)
        else:
            core = int(core) if isinstance(core, (int, np.integer)) and core >= 2 else None
        return _shift_support(
            classification, policies, estimands, getattr(estimator, "reference", None), core, core
        )
    return point_policy_maps(
        classification,
        policies,
        estimands=estimands,
        reference=getattr(estimator, "reference", None),
    )


def _analytic_riesz_twin(key: SupportKey) -> SupportKey | None:
    """The shipped TMLE key an analytic point Riesz key reproduces, or ``None``.

    The covariate submodel is the shipped default fluctuation and the weighted submodel is
    ``target_weights=True``, which the key already carries, so the twin drops the Riesz
    options and names the ``tmle`` engine.
    """
    options = dict(key.options)
    if key.engine != ("riesz_tmle",) or options.get("representer") != "analytic":
        return None
    return replace(
        key,
        engine=("tmle",),
        options=tuple(item for item in key.options if item[0] not in RIESZ_OPTION_VALUES),
    )


def band_shape(
    *, cluster: object = None, weighted: bool = False, repeated: bool = False
) -> BandShape:
    """The shape of a band, for :func:`band_support`.

    Parameters
    ----------
    cluster : object, default=None
        The fit's cluster codes, or ``None``.
    weighted : bool, default=False
        Whether the fit reads observation weights.
    repeated : bool, default=False
        Whether the band takes the median critical value over the draws of a split.

    Returns
    -------
    {"plain", "clustered", "weighted", "repeated"}
        The first that applies, in the order repeated, clustered, weighted.

    Examples
    --------
    >>> from cleverly._support import band_shape
    >>> band_shape(), band_shape(weighted=True), band_shape(cluster=[0, 1], weighted=True)
    ('plain', 'weighted', 'clustered')
    """
    if repeated:
        return "repeated"
    if cluster is not None:
        return "clustered"
    return "weighted" if weighted else "plain"


def band_support(
    classification: Classification | None,
    status: str,
    supports: Iterable[Support],
    kind: Kind = "band",
    options: BandOption = DEFAULT_BAND_OPTION,
    draws: int | None = None,
    shape: BandShape = "plain",
    targets: Iterable[Target | None] = (),
    *,
    names: Iterable[str] | None = None,
    alpha: float | None = None,
) -> Support:
    """What a simultaneous band carries: its row's band kind, combined with its estimates.

    A multiplier band also needs its ``(multiplier_kind, band_scale, band_reference)`` triple
    among the row's ``band_options``. An unlisted triple makes only the band experimental: the
    fit's classification, and so the support of each pointwise estimate, does not read the
    multiplier. A row's ``band`` shortfall states a reading of the default band, so a listed
    triple other than the default does not read it. A ``band_reference="t"`` band of any
    ``shape`` but ``"plain"`` is experimental on every row, because no registered cell measures
    one.

    Parameters
    ----------
    classification : Classification or None
        The classification of the fit, or ``None`` for a band built outside a classified fit.
    status : str
        The inference status of the fit.
    supports : iterable of Support
        The support of each estimate the band covers.
    kind : {"band", "bootstrap_band"}, default="band"
        The band's kind: the influence-curve multiplier band, or the studentized bootstrap
        sup-t band.
    options : tuple of str, default ("mammen", "logit", "normal")
        The band's ``(multiplier_kind, band_scale, band_reference)``. Read only for
        ``kind="band"``.
    draws : int or None, default=None
        The band's multiplier draws. An option whose row names a measured draw count needs
        at least that many; ``None`` never meets it.
    shape : {"plain", "clustered", "weighted", "repeated"}, default="plain"
        What the band is built over (:func:`band_shape`). Read only for a ``"t"`` band.
    targets : iterable of Target or None, default ()
        What each member estimates. When they are exactly one of the row's
        :attr:`SupportRow.measured_bands`, the members count by their records from before the
        target check, because a cell of the row scored this band itself.
    names : iterable of str or None, default None
        The names in the returned band, one per support record. Required on rows with
        a joint family restriction.
    alpha : float or None, default None
        The returned band's error probability, required on the same rows.

    Returns
    -------
    Support
        ``supported`` only when the row licenses ``kind``, lists ``options`` for a multiplier
        band with no shortfall, and every estimate is supported on that row.
        ``experimental`` otherwise.

    Examples
    --------
    >>> from cleverly._support import band_support
    >>> band_support(None, "influence_curve", [], options=("mammen", "logit", "normal")).label
    'experimental'
    """
    row = None if classification is None else classification.row
    if (
        kind == "band"
        and row is not None
        and classification is not None
        and options != DEFAULT_BAND_OPTION
        and options in row.band_options
    ):
        # A band shortfall states a red reading of the default band; this triple has cells of
        # its own on the row.
        unbound = replace(
            row, shortfalls=tuple(item for item in row.shortfalls if item[0] != "band")
        )
        classification = replace(classification, row=unbound)
    supports = tuple(supports)
    members = frozenset(targets)
    if row is not None and members and members in row.measured_bands:
        supports = tuple(before_target_check(support) for support in supports)
    if supports and classification is not None:
        # Each estimate of the fit carries the fit's conditions and width already, so the
        # band's own kind reads the row alone. The combination drops a repeated reason only when
        # the whole reason repeats, so members whose reasons differ elsewhere, as with a
        # sparse-arm sentence, can each state the width.
        classification = replace(classification, conditions=(), design_width=None)
    if (
        supports
        and classification is not None
        and (classification.density_gaps or classification.t21_targets is not None)
    ):
        # As for conditions, state a gap once. A reconstruction can find new gaps,
        # so keep every reason not already carried by an experimental member.
        failures = [s.reason for s in supports if s.label == "experimental"]
        classification = replace(
            classification,
            density_gaps=tuple(
                gap
                for gap in classification.density_gaps
                if not any(gap in reason for reason in failures)
            ),
            t21_targets=None
            if any(_T21_PROPERTY_GAP in reason for reason in failures)
            else classification.t21_targets,
        )
    kind_support = support_for(
        classification, status, None, kind=kind, shown_reasons=uncounted_arm_reasons(supports)
    )
    option_reasons: list[str] = []
    if (
        kind == "band"
        and row is not None
        and classification is not None
        and row.licenses(kind, classification.key.family)
    ):
        if row.band_requirement is not None:
            required, measured_alpha = row.band_requirement
            returned = tuple(names) if names is not None else ()
            if (
                len(returned) != len(supports)
                or not returned
                or not all(isinstance(name, str) for name in returned)
                or len(set(returned)) != len(returned)
            ):
                option_reasons.append(
                    "The band needs a distinct target name for each of its members."
                )
            elif set(returned) != required:
                changes = []
                if missing := required.difference(returned):
                    changes.append("omits " + ", ".join(sorted(missing)))
                if extra := set(returned) - required:
                    changes.append("adds " + ", ".join(sorted(extra)))
                option_reasons.append(
                    f"Row {row.id} measured simultaneous coverage for "
                    f"{', '.join(sorted(required))} together. This band {' and '.join(changes)}."
                )
            if alpha != measured_alpha:
                option_reasons.append(
                    f"Row {row.id} measured simultaneous coverage at the "
                    f"{1 - measured_alpha:.0%} confidence level only."
                )
        if options not in row.band_options:
            listed = " and ".join(_option_text(option) for option in row.band_options)
            option_reasons.append(
                f"Row {row.id} measured its simultaneous band with {listed} only, and this "
                f"band uses {_option_text(options)}, which has {UNMEASURED_BAND_OPTION}."
            )
        option_reasons.extend(
            text for option, text in row.band_option_shortfalls if option == options
        )
        for option, measured in row.band_option_draws:
            if option == options and (draws is None or draws < measured):
                option_reasons.append(
                    f"Row {row.id} measured this band at {measured:,} multiplier draws, and "
                    f"this band uses {'an unstated number' if draws is None else f'{draws:,}'}."
                )
    if kind == "band" and options[2] == "t" and shape != "plain":
        option_reasons.append(f"No band-t-reference cell measures a {shape} t band.")
    records = [kind_support, *supports]
    if option_reasons:
        records.insert(
            1,
            Support(
                "experimental",
                " ".join(option_reasons),
                row=None if row is None else row.id,
                limits=() if row is None else row.limits,
            ),
        )
    shown = supplies_inference(status)
    return combine_support(records, interval="wald" if shown else "point", width_kind=kind)


def _option_text(option: BandOption) -> str:
    """A band triple as the keywords that build it."""
    multiplier_kind, band_scale, band_reference = option
    return (
        f"multiplier_kind={multiplier_kind!r} with band_scale={band_scale!r} and "
        f"band_reference={band_reference!r}"
    )


# --------------------------------------------------------------------- record switch


_RECORDS_OFF: ContextVar[bool] = ContextVar("cleverly_support_records_off", default=False)


@contextmanager
def records_off() -> Iterator[None]:
    """Turn the record switch off for the block.

    For a silent preview of a call that the call itself then repeats, such as the cost
    check's plan step: the call writes its own records, once.
    """
    token = _RECORDS_OFF.set(True)
    try:
        yield
    finally:
        _RECORDS_OFF.reset(token)


def recording_directory() -> Path | None:
    """The directory the record switch names, or ``None`` when it is off.

    Returns
    -------
    Path or None
        The value of :data:`RECORD_ENVIRONMENT_VARIABLE` as a path, or ``None`` when it is
        unset or empty, or inside :func:`records_off`.
    """
    if _RECORDS_OFF.get():
        return None
    value = os.environ.get(RECORD_ENVIRONMENT_VARIABLE, "")
    return Path(value) if value else None


def _first_test_frame() -> str | None:
    """The first caller frame in a ``tests`` directory, as ``file:line``."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if f"{os.sep}tests{os.sep}" in name:
            return f"{name}:{frame.f_lineno}"
        frame = frame.f_back  # type: ignore[assignment]
    return None


def _append(directory: Path, payload: dict[str, Any]) -> None:
    """Append one JSON line with the context every record shares."""
    payload = {
        **payload,
        "pytest": os.environ.get("PYTEST_CURRENT_TEST"),
        "test_frame": _first_test_frame(),
        "argv0": sys.argv[0] if sys.argv else None,
        "subdirectory": directory.name,
        "pid": os.getpid(),
    }
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{os.getpid()}.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=_jsonable, sort_keys=True) + "\n")


def record_refusal_site(
    site: str,
    refusal_code: str,
    roadmap: str | None,
    *,
    flagged: bool = False,
) -> None:
    """Record that a group-A or flagged refusal site was reached. A no-op with the switch off.

    Call it where the refusal is built, before the raise. It never changes the raise.

    Parameters
    ----------
    site : str
        A literal id written at the call site.
    refusal_code : str
        The reason code of the refusal.
    roadmap : str or None
        The roadmap id the refusal names.
    flagged : bool, default False
        Whether the plan holds the site as a refusal until the owner decides.
    """
    directory = recording_directory()
    if directory is None:
        return
    _append(
        directory,
        {
            "record": "refusal_site",
            "site": site,
            "code": str(refusal_code),
            "roadmap": roadmap,
            "flagged": flagged,
        },
    )


def _fit_outcome(result: Any, estimates: Mapping[str, Any], key: SupportKey) -> dict[str, Any]:
    """What a finished fit shows today, in the terms the phase-1 tables need."""
    statuses = sorted({str(estimate.inference) for estimate in estimates.values()})
    clusters_known = key.dependence != "iid"
    bootstrap = [
        getattr(estimate.bootstrap, "inferential", None)
        for estimate in estimates.values()
        if getattr(estimate, "bootstrap", None) is not None
    ]
    return {
        "statuses": statuses,
        "supplies_inference": [bool(supplies_inference(s)) for s in statuses],
        "clustered": clusters_known,
        "bootstrap_attached": bool(bootstrap),
        "bootstrap_inferential_today": bool(bootstrap) and all(bootstrap),
        "band_built_today": getattr(result, "simultaneous", None) is not None,
        "n_estimates": len(estimates),
    }


def record_fit(
    classification: Classification | None,
    result: Any = None,
    *,
    estimates: Mapping[str, Any] | None = None,
    source: str = "fit",
) -> None:
    """Record one classification, with what the finished fit shows today.

    A no-op with the switch off. Call it once with the classification when the fit starts,
    and again with the result when it ends.

    Parameters
    ----------
    classification : Classification or None
        The classification, or ``None`` when it could not be computed.
    result : Any, default None
        The finished result. ``None`` records the classification alone, unless ``estimates``
        is given.
    estimates : mapping of str to ParameterEstimate or None, default None
        The estimates of a call that returns no result, such as ``retarget``.
    source : str, default "fit"
        The entry point that classified.
    """
    directory = recording_directory()
    if directory is None or classification is None:
        return
    outcome = estimates if estimates is not None else getattr(result, "estimates", None)
    payload: dict[str, Any] = {
        "record": "classification" if outcome is None else "fit_outcome",
        "source": source,
        "key": classification.key.to_json(),
        "learners": {
            role: None if cls is None else f"{cls.__module__}.{cls.__qualname__}"
            for role, cls in classification.learners.items()
        },
        "label": classification.label,
        "row": None if classification.row is None else classification.row.id,
        "nearest": classification.nearest,
        # A condition with no roadmap item, such as the truncation condition, records its code.
        "conditions": [
            condition.roadmap or condition.reason.value for condition in classification.conditions
        ],
    }
    if outcome is not None:
        payload.update(_fit_outcome(result, outcome, classification.key))
    _append(directory, payload)


def _record_error(directory: Path, source: str, error: Exception) -> None:
    """Record that the classifier failed, so a measurement run shows the failure."""
    _append(
        directory,
        {"record": "classification_error", "source": source, "error": repr(error)[:500]},
    )


def classify_point_fit(
    estimator: Any,
    data: Any,
    estimands: Sequence[str],
    *,
    source: str,
    conditions: Sequence[Refusal] = (),
    g_bounds: tuple[float, float] | None = None,
    g_bounds_conditional: tuple[float, float] | None = None,
    nuisance_bound: float | None = None,
    fits_outcome: bool | None = None,
) -> Classification | None:
    """Classify a point-treatment fit before any learner runs.

    A classifier failure never reaches the caller. It is recorded when the switch is on, and
    the function returns ``None``, so the fit runs and its estimates carry
    :data:`UNCLASSIFIED`.

    Parameters
    ----------
    estimator : TMLE
        The estimator.
    data : CausalData
        The prepared data.
    estimands : sequence of str
        The resolved estimand names.
    source : str
        The entry point, such as ``"TMLE._fit_single"``.
    conditions : sequence of Refusal, default ()
        The group-A conditions the fit meets.
    g_bounds : tuple of float or None, default None
        The mean-family pair the fit targets, or ``None`` for the estimator's own.
    g_bounds_conditional : tuple of float or None, default None
        The ATT/ATC pair the fit targets, or ``None`` for the estimator's own.
    nuisance_bound : float or None, default None
        The missingness and intermediate floor the fit targets, or ``None`` for the
        estimator's own.
    fits_outcome : bool or None, default None
        Whether a retarget uses fitted outcome regressions. Omit for an initial fit.

    Returns
    -------
    Classification or None
        The classification, to pass to :func:`record_fit` with the finished result.
    """
    try:
        classification = classify(
            estimator,
            data,
            estimands,
            conditions,
            g_bounds=g_bounds,
            g_bounds_conditional=g_bounds_conditional,
            nuisance_bound=nuisance_bound,
            fits_outcome=fits_outcome,
        )
        if classification.row is not None and classification.row.targets is not None:
            arms = arm_targets(data, estimator._reference_arm(data))
            classification = replace(classification, arms=arms)
    except Exception as error:
        directory = recording_directory()
        if directory is not None:
            _record_error(directory, source, error)
        return None
    record_fit(classification, source=source)
    return classification


def classify_longitudinal_fit(
    estimator: Any,
    data: Any,
    *,
    source: str,
    outcome_kind: str,
    outer_folds: int,
    repeats: int,
    known_factors: Iterable[str],
    known_nodes: Iterable[str],
    has_msm: bool,
    regimen_kinds: Iterable[str],
    tuned_cap: bool = False,
    tuned_atoms: bool = False,
    fitted_policy: bool = False,
    separable_first: int | None = None,
    tilt_ratio: float | None = None,
    rr_delta: tuple[float, float] | None = None,
    plans: Iterable[Any] = (),
) -> Classification | None:
    """Classify a longitudinal fit before any mechanism is fitted.

    A classifier failure never reaches the caller, as in :func:`classify_point_fit`. The
    truncation condition (:func:`longitudinal_truncation`) and the policy-map condition
    (:func:`longitudinal_policy_maps`) are applied to the matched row.

    Parameters
    ----------
    estimator : LTMLE
        The estimator.
    data : LongitudinalData
        The prepared panel.
    source : str
        The entry point.
    outcome_kind : str
        ``"end_of_study"``, ``"survival"``, ``"competing"`` or ``"repeated"``.
    outer_folds : int
        The fewest realized folds of the fit's splits, ``1`` for an in-sample fit.
    repeats : int
        How many splits the reported median combines.
    known_factors : iterable of str
        The treatment and censoring columns whose factor the data declares known.
    known_nodes : iterable of str
        The same factors by role and node, ``known_treatment@t`` or ``known_censoring@t``.
    has_msm : bool
        Whether the fit reports working-model coefficients.
    regimen_kinds : iterable of str
        The kinds of regimen the fit reports: members of :data:`REGIMEN_KINDS`.
    tuned_cap : bool, default False
        Whether a regimen has a policy cap tuned on the data.
    tuned_atoms : bool, default False
        Whether a tuned cap moves a dose with declared atoms.
    fitted_policy : bool, default False
        Whether a regimen has a fitted-policy node.
    separable_first : int or None, default None
        The 1-based position of the cause a ``Separable`` regimen counts first, or ``None``.
    tilt_ratio : float or None, default None
        The fit's largest odds-tilt ratio (:func:`regimen_tilt_measures`).
    rr_delta : tuple of float or None, default None
        The smallest and largest ``RiskRatioTilt`` delta (:func:`regimen_tilt_measures`).
    plans : iterable of Plan, default ()
        The resolved plans, whose policy nodes the policy-map condition reads.

    Returns
    -------
    Classification or None
        The classification, to pass to :func:`record_fit` with the finished result.
    """
    try:
        key, learners = longitudinal_key(
            estimator,
            data,
            outcome_kind=outcome_kind,
            outer_folds=outer_folds,
            repeats=repeats,
            known_factors=known_factors,
            known_nodes=known_nodes,
            has_msm=has_msm,
            regimen_kinds=regimen_kinds,
            tuned_cap=tuned_cap,
            tuned_atoms=tuned_atoms,
            fitted_policy=fitted_policy,
            separable_first=separable_first,
            tilt_ratio=tilt_ratio,
            rr_delta=rr_delta,
        )
        classification = longitudinal_policy_maps(
            longitudinal_truncation(
                classify_key(key, learners), estimator, data, known_nodes=key.qualifiers
            ),
            plans,
        )
    except Exception as error:
        directory = recording_directory()
        if directory is not None:
            _record_error(directory, source, error)
        return None
    record_fit(classification, source=source)
    return classification


def classify_blip_fit(
    estimator: Any,
    data: Any,
    *,
    source: str,
    outer_folds: int,
    nodes: tuple[int, ...],
    covariate_features: bool,
    pre_node_censoring: bool,
) -> Classification | None:
    """Classify a blip projection fit before any learner is fitted.

    Only the rows of the blip estimator are searched, so a nearest row is always a ``G66`` row.
    A classifier failure never reaches the caller, as in
    :func:`classify_point_fit`.

    Parameters
    ----------
    estimator : BlipProjection
        The estimator.
    data : LongitudinalData
        The prepared panel.
    source : str
        The entry point.
    outer_folds : int
        The realized folds of the fit's split, ``1`` for an in-sample fit.
    nodes : tuple of int
        The declared nodes, counted from one.
    covariate_features : bool
        Whether a feature reads a time-varying covariate.
    pre_node_censoring : bool
        Whether a unit is censored before a declared node.

    Returns
    -------
    Classification or None
        The classification, to pass to :func:`record_fit` with the finished result.
    """
    try:
        key, learners = blip_key(
            estimator,
            data,
            outer_folds=outer_folds,
            nodes=nodes,
            covariate_features=covariate_features,
            pre_node_censoring=pre_node_censoring,
        )
        # Only a row of the blip estimator is near: a row of another engine differs in nearly
        # every option, and naming them would point the reader at keywords this fit lacks.
        own = [row for row in registered_rows() if row.key.engine == key.engine]
        from .longitudinal.estimator import _known_nodes

        classification = longitudinal_truncation(
            classify_key(key, learners, rows=own), estimator, data, _known_nodes(data)
        )
    except Exception as error:
        directory = recording_directory()
        if directory is not None:
            _record_error(directory, source, error)
        return None
    record_fit(classification, source=source)
    return classification


def classify_structural_fit(
    estimator: Any,
    data: Any,
    *,
    source: str,
    cross_fitted: bool,
    has_regimens: bool,
    covariate_features: bool,
    outer_folds: int,
    distinct_splits: int,
    combined_splits: int,
    split_source: str,
) -> Classification | None:
    """Classify a structural nested mean fit before any nuisance is fitted.

    A classifier failure never reaches the caller, as in :func:`classify_point_fit`.

    Parameters
    ----------
    estimator : StructuralNestedMean
        The estimator.
    data : LongitudinalData
        The prepared panel.
    source : str
        The entry point.
    cross_fitted : bool
        Whether the outer split holds more than one fold.
    has_regimens : bool
        Whether the fit declares static regimens.
    covariate_features : bool
        Whether a blip feature reads a time-varying covariate.
    outer_folds : int
        The fewest realized folds of the fit's splits.
    distinct_splits : int
        How many distinct partitions the fit's splits hold.
    combined_splits : int
        How many splits the median rule combines.
    split_source : {"drawn", "frozen"}
        Whether the fit drew its splits or was given them as ``frozen_folds``.

    Returns
    -------
    Classification or None
        The classification, to pass to :func:`record_fit` with the finished result.
    """
    try:
        key, learners = structural_key(
            estimator,
            data,
            cross_fitted=cross_fitted,
            has_regimens=has_regimens,
            covariate_features=covariate_features,
            outer_folds=outer_folds,
            distinct_splits=distinct_splits,
            combined_splits=combined_splits,
            split_source=split_source,
        )
        classification = classify_key(key, learners)
    except Exception as error:
        directory = recording_directory()
        if directory is not None:
            _record_error(directory, source, error)
        return None
    record_fit(classification, source=source)
    return classification
