"""Every number a study's prose quotes, resolvable from the committed artefacts.

A measured value typed into a document is a copy with no gate on it.  It was wrong here on
the first attempt -- a bound of 0.0145269 rendered as 0.0146 -- and a wrong figure in a
document whose whole claim is "verify every value in the summary" is worse than a missing
one.  So the documents name quantities instead of repeating numbers, and this module is the
vocabulary: a name resolves against the artefacts, and the documentation gate checks that
what is printed is what resolves, at the precision it was printed to.
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from tests.studies.evidence import failures, property_verdicts
from tests.studies.evidence.manifest import read_rows
from tests.studies.evidence.registry import StudyRecord

#: Artefact file names, and the columns each is keyed by.
ARTIFACTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "replicates": ("replicates.parquet", ()),
    "summary": ("summary.csv", ("implementation", "scenario", "estimand")),
    "performance": ("performance-tests.csv", ("implementation", "scenario", "estimand")),
    "equivalence": ("equivalence.csv", ("scenario", "estimand")),
    "property_replicates": ("property-replicates.parquet", ()),
    "properties": ("properties.csv", ("property", "cell")),
}

#: The one optional result file this vocabulary reads, under the short name it gets.
#:
#: Not an entry in :data:`ARTIFACTS`, because every study publishes each file listed there
#: and only a study with a ``fit-diagnostics.csv`` hook publishes this one.  A study that
#: declares it gains the three ``score_audit`` counts below and nothing else changes.
FIT_DIAGNOSTICS_FILE = "fit-diagnostics.csv"
FIT_DIAGNOSTICS = "fit_diagnostics"

#: The second optional result file: the truth harness of a learned-rule study, one row per
#: primary replication.  A study that declares it gains one ``mean_oracle_se_<scenario>``
#: aggregate per scenario, so a page quotes the descriptive oracle standard error by name.
#: ``learned-rule-strata`` writes one row per replication and parameter under its own name,
#: :data:`STRATA_HARNESS_FILE`, and is read under the same short name.
HARNESS_FILE = "harness.csv.gz"
STRATA_HARNESS_FILE = "strata-harness.csv.gz"
HARNESS = "harness"
#: The descriptive columns of a harness that a page quotes as a mean: the margin columns of
#: ``learned-rule-strata`` and the two extra terms of the stacked variance identity of
#: ``learned-rule-stacked``. Each gains a ``<column>_mean_<scenario>`` aggregate, the mean over
#: the scenario's replications.
MARGIN_COLUMNS = ("boundary_disagreement", "boundary_treated_share", "cross_term", "between_term")

#: The failure files (RM39a2), which a study publishes only when a fit failed.  ``accounting``
#: rows are quotable as ``accounting[performance/<implementation>/<scenario>/<estimand>/<leg>]``
#: or ``accounting[equivalence/<implementation>/<scenario>/<estimand>/<leg>]``.
FAILURES = "failures"
ACCOUNTING = "accounting"
ACCOUNTING_KEYS = ("table", "implementation", "scenario", "estimand", "leg")

#: The third optional result file: the design gap of the per-arm outcome-adaptive study, one
#: row per scenario and estimand.  A page quotes a row by the reference form,
#: ``design_gap[binary_active/ate]:mean_design_gap``, as it quotes a row of :data:`ARTIFACTS`.
DESIGN_GAP_FILE = "design-gap.csv"
DESIGN_GAP = "design_gap"
#: The fourth optional result file: the descriptive pairing of the replicates a comparator fit
#: without an adapter, one row per scenario.  A page quotes a row as
#: ``r_selection_summary[binary_lasso]:compared_replicates``.
SELECTION_SUMMARY_FILE = "r-selection-summary.csv"
SELECTION_SUMMARY = "r_selection_summary"

#: The per-key agreement table of a study that pairs replicate by replicate with its comparator
#: (``adaptive-iptw-pairing``): the 99th-percentile gap in the subject's standard errors, the
#: key's bound, and whether the key carries a verdict.
AGREEMENT_FILE = "agreement.csv"
AGREEMENT = "agreement"

#: The controls and the reported readings of ``adaptive-tmle-trial``: one row per control and
#: scenario (``controls[efficiency/a0]:value``) and one row per scenario with the coverage of
#: each of the three targets (``reported[b1y]:psi_coverage``).
CONTROLS_FILE = "controls.csv"
CONTROLS = "controls"
REPORTED_FILE = "reported.csv"
REPORTED = "reported"
#: The record of a declared supplement that reads more of a registered run's own fits, in a
#: ``supplement/`` directory beside its artefacts (``learner-assessment-dose``, review B3).
#: Read when the file exists, so the study module, whose bytes the run's manifest hashes, need
#: not list it; a page quotes ``supplement[<pipeline>/<n>/<reading>/<label>]:value`` or
#: ``:count``.
SUPPLEMENT = "supplement"
SUPPLEMENT_FILE = "supplement/summary.csv"
SUPPLEMENT_KEYS = ("pipeline", "n", "reading", "label")
#: The printed readings of a study whose properties module writes a ``printed.csv`` of JSON
#: values, one per declared printed item (``learner-assessment-families``, X130 Part D). A page
#: quotes ``printed[<column>/<key>/.../<key>]:value``, the number at that path of the column's
#: JSON value. Read when the file exists.
PRINTED = "printed"
PRINTED_FILE = "printed.csv"
#: The descriptive readings a repeated-split study publishes beside its properties
#: (``structural-nested-mean-repeated``, as ``property_artifacts``): the paired shift of each cell
#: against its partner study on the same replicates, the share of fits whose shipped standard
#: error exceeds the one without the split spread, and the redraw shares of each fit set.  A page
#: quotes ``paired_readings[interval_calibration/<cell>]:se_ratio_shift``, or an extreme over a
#: pattern of cells (:data:`AGGREGATE_SUFFIXES`).
PAIRED_READINGS = "paired_readings"
PAIRED_READINGS_FILE = "paired-readings.csv"
SPLIT_SPREAD = "split_spread"
SPLIT_SPREAD_FILE = "split-spread.csv"
SPLIT_REDRAWS = "split_redraws"
SPLIT_REDRAWS_FILE = "split-redraws.csv"
#: The committed sizing record of a study whose replication count a declared rule set before the
#: run.  A page quotes ``sizing[<key>/.../<key>]:<last key>``, the number at that path of the JSON
#: object, so ``sizing[family_pass]:pooled`` or ``sizing[]:designed_red_chance``.
SIZING = "sizing"
SIZING_FILE = "pilot/sizing.json"
OPTIONAL_ARTIFACTS: dict[str, tuple[str, tuple[str, ...]]] = {
    PAIRED_READINGS: (PAIRED_READINGS_FILE, ("property", "cell")),
    SPLIT_SPREAD: (SPLIT_SPREAD_FILE, ("property", "cell")),
    SPLIT_REDRAWS: (SPLIT_REDRAWS_FILE, ("fit_set",)),
    DESIGN_GAP: (DESIGN_GAP_FILE, ("scenario", "estimand")),
    CONTROLS: (CONTROLS_FILE, ("control", "scenario")),
    REPORTED: (REPORTED_FILE, ("scenario",)),
    SELECTION_SUMMARY: (SELECTION_SUMMARY_FILE, ("scenario",)),
    AGREEMENT: (AGREEMENT_FILE, ("scenario", "estimand")),
}

#: The columns of :data:`SELECTION_SUMMARY_FILE` that summarize the compared replicates.  With
#: no compared replicate each is NaN, and :func:`citation` prints :data:`NO_COMPARISON`.
COMPARED_STATISTICS = frozenset(
    {
        "mean_difference",
        "sd_difference",
        "ci_lower",
        "ci_upper",
        "max_abs_difference",
        "rmse_cleverly",
        "rmse_reference",
    }
)
#: What a page prints for a statistic of zero compared replicates.
NO_COMPARISON = "no replicate compared"

#: The column that marks ``fit-diagnostics.csv`` as a score audit.  The per-arm
#: outcome-adaptive study writes a file of the same name with the mechanism columns
#: :data:`MECHANISM_COLUMNS` instead, and gains the aggregates of
#: :func:`_mechanism_aggregates` rather than the score-audit counts.
SCORE_AUDIT_COLUMN = "score_passed"
MECHANISM_COLUMNS = ("rows_at_bound", "gn_max_abs_diff")

#: A column suffix that reads an extreme or the mean of a column over every row a pattern of keys
#: selects, so ``properties[split_variance_witness/*__indep]:se_ratio__max`` is the largest SE
#: ratio of the ``indep`` cells.  A key is a :mod:`fnmatch` pattern only under such a suffix; a
#: plain column still selects exactly one row.
AGGREGATE_SUFFIXES: dict[str, Callable[[pd.Series], float]] = {
    "__min": lambda column: float(column.min()),
    "__max": lambda column: float(column.max()),
    "__mean": lambda column: float(column.mean()),
}

#: A key may carry one balanced pair of brackets of its own, as the estimand
#: ``ey_learned_rule[learned rule]`` does.  An unbalanced bracket does not match.
_REFERENCE = re.compile(
    r"^(?P<artifact>\w+)\[(?P<keys>(?:[^\[\]]|\[[^\[\]]*\])*)\]:(?P<column>\w+)$"
)


class Artifacts(dict[str, pd.DataFrame]):
    """A study's artefacts by short name, each row file read the first time it is looked up.

    A document or a claim rarely reads the replication rows, and a study of tens of millions
    of rows takes gigabytes to hold them.  A row file is read whole on its first lookup and
    kept; ``in`` and :meth:`get` see it before then.

    Parameters
    ----------
    frames : Mapping
        The artefacts read already.
    pending : Mapping
        The row files not read yet, by short name.
    """

    def __init__(self, frames: Mapping[str, pd.DataFrame], pending: Mapping[str, Any]) -> None:
        super().__init__(frames)
        self._pending = dict(pending)

    def __missing__(self, key: str) -> pd.DataFrame:
        if key not in self._pending:
            raise KeyError(key)
        frame = read_rows(self._pending.pop(key))
        self[key] = frame
        return frame

    def __contains__(self, key: object) -> bool:
        return super().__contains__(key) or key in self._pending

    def get(self, key: str, default: Any = None) -> Any:
        """The artefact ``key``, read now if it is a row file, else ``default``."""
        return self[key] if key in self else default  # noqa: SIM401


def load(record: StudyRecord) -> Artifacts:
    """Every committed artefact of a study, keyed by its short name.

    The row files are read on first lookup (:class:`Artifacts`).
    """
    frames = {
        name: pd.read_csv(record.artifact(filename))
        for name, (filename, _) in ARTIFACTS.items()
        if name != "properties" and not filename.endswith(".parquet")
    }
    pending = {
        name: record.artifact(filename)
        for name, (filename, _) in ARTIFACTS.items()
        if filename.endswith(".parquet")
    }
    frames["properties"] = property_verdicts.read_property_table(record)
    if FIT_DIAGNOSTICS_FILE in record.extra_artifacts:
        frames[FIT_DIAGNOSTICS] = pd.read_csv(record.artifact(FIT_DIAGNOSTICS_FILE))
    harness_file = _harness_file(record)
    if harness_file is not None:
        frames[HARNESS] = pd.read_csv(record.artifact(harness_file))
    for name, (filename, _) in OPTIONAL_ARTIFACTS.items():
        if filename in record.extra_artifacts or filename in record.property_artifacts:
            frames[name] = pd.read_csv(record.artifact(filename))
    if record.artifact(SIZING_FILE).exists():
        frames[SIZING] = pd.DataFrame(
            {"value": [record.artifact(SIZING_FILE).read_text(encoding="utf-8")]}
        )
    for name, filename in ((FAILURES, failures.FAILURES), (ACCOUNTING, failures.ACCOUNTING)):
        path = record.artifact(filename)
        if path.exists():
            frames[name] = pd.read_csv(path, keep_default_na=False, na_values=[""])
    if record.artifact(SUPPLEMENT_FILE).exists():
        frames[SUPPLEMENT] = pd.read_csv(record.artifact(SUPPLEMENT_FILE))
    if record.artifact(PRINTED_FILE).exists():
        frames[PRINTED] = pd.read_csv(record.artifact(PRINTED_FILE))
    return Artifacts(frames, pending)


def _printed_value(name: str, keys: list[str], column: str, frame: pd.DataFrame) -> float:
    """One number of a ``printed.csv`` JSON value, at the path ``keys[1:]`` of item ``keys[0]``."""
    if column != "value":
        raise KeyError(f"{name!r}: printed readings publish only the column 'value'")
    selected = frame.loc[frame["column"].astype(str) == keys[0]]
    if len(selected) != 1:
        raise KeyError(f"{name!r} selects {len(selected)} printed items, expected exactly one")
    found: Any = json.loads(str(selected.iloc[0]["value"]))
    for key in keys[1:]:
        if not isinstance(found, dict) or key not in found:
            raise KeyError(f"{name!r}: the printed item has no key {key!r}")
        found = found[key]
    if isinstance(found, bool) or not isinstance(found, int | float):
        raise KeyError(f"{name!r} names a printed value that is not a number: {found!r}")
    return float(found)


def _sizing_value(name: str, keys: list[str], column: str, frame: pd.DataFrame) -> float:
    """The number at the path ``keys + [column]`` of a committed ``sizing.json``."""
    found: Any = json.loads(str(frame.iloc[0]["value"]))
    for key in [*keys, column]:
        if not isinstance(found, dict) or key not in found:
            raise KeyError(f"{name!r}: the sizing record has no key {key!r}")
        found = found[key]
    if isinstance(found, bool) or not isinstance(found, int | float):
        raise KeyError(f"{name!r} names a sizing value that is not a number: {found!r}")
    return float(found)


def _fit_diagnostic_columns(record: StudyRecord) -> frozenset[str]:
    """The header of a study's ``fit-diagnostics.csv``, or nothing when it publishes none."""
    if FIT_DIAGNOSTICS_FILE not in record.extra_artifacts:
        return frozenset()
    return frozenset(pd.read_csv(record.artifact(FIT_DIAGNOSTICS_FILE), nrows=0).columns)


def _subject(frame: pd.DataFrame, implementation: str) -> pd.DataFrame:
    return frame.loc[frame["implementation"] == implementation]


def _scored(frame: pd.DataFrame) -> pd.DataFrame:
    """The property rows a pass count is allowed to read.

    A diagnostic row has no rule to fail.  :func:`~tests.studies.evidence.property_verdicts.
    fold_policy_diagnostics` writes ``passed`` and ``property_passed`` ``True`` on every one
    of them, because the family reports a comparison rather than deciding a verdict.  Such a
    row counted in ``property_cells_passed`` raises the published ratio by adding a cell
    that cannot fail, so the ratio would improve when a study added diagnostics and nothing
    else.  The rows are published separately, as ``property_cells_reported``.
    """
    return frame.loc[frame["role"] != property_verdicts.DIAGNOSTIC_ROLE]


def _diagnostic(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["role"] == property_verdicts.DIAGNOSTIC_ROLE]


def _displacement(frame: pd.DataFrame, implementation: str) -> pd.Series:
    r"""How far targeting moved each estimate, in units of its own standard error.

    :math:`|\hat\psi - \hat\psi^{0}| / \widehat{SE}`, the scale-free form, because the
    absolute one is a number about the estimand's units and says nothing across studies.

    What ``initial_estimate`` means is the study's to state and is **not** uniform: for a
    sequential estimator it is the earliest node's regression of an *already targeted* later
    node, so this measures the final fluctuation rather than the whole targeting step.  A
    study whose plug-in is genuinely untargeted measures the whole of it.  Published so a
    reader can see which, rather than inferred from a shared pass/fail that cannot tell them
    apart.
    """
    rows = _subject(frame, implementation)
    return (rows["estimate"] - rows["initial_estimate"]).abs() / rows["std_error"]


def _own(recorded: pd.DataFrame | None) -> pd.DataFrame | None:
    """``recorded`` without the induced ``paired_input_missing`` records."""
    if recorded is None:
        return None
    return recorded.loc[recorded["class"] != failures.PAIRED_INPUT_MISSING]


def _aggregates(record: StudyRecord) -> dict[str, Callable[[Mapping[str, pd.DataFrame]], float]]:
    """Study-independent headline quantities, derived rather than declared."""
    subject = record.implementation

    def count(frame: pd.DataFrame) -> float:
        return float(len(frame))

    # A descriptive paired comparison publishes no ``passed`` column, so it has no pass count.
    paired_passed: dict[str, Callable[[Mapping[str, pd.DataFrame]], float]] = (
        {}
        if record.paired_role == "descriptive"
        else {"paired_tests_passed": lambda data: float(data["equivalence"]["passed"].sum())}
    )
    return {
        **paired_passed,
        "max_targeting_displacement": lambda data: float(
            _displacement(data["replicates"], subject).max()
        ),
        "median_targeting_displacement": lambda data: float(
            _displacement(data["replicates"], subject).median()
        ),
        "replicates": lambda data: float(record.replicates),
        # The comparator's own failed fits, zero for a study with no ``failures.csv``, and
        # their share of the comparator's scenario fits.  The subject's lost fits are counted
        # apart, because each side has its own bound, and so are the reference fits a lost
        # subject fit left without an input (``paired_input_missing``), which the subject pays.
        "reference_failures": lambda data: float(
            failures.missing_fits(_own(data.get(FAILURES)), record, str(record.reference))
        ),
        "failure_rate": lambda data: (
            float(failures.missing_fits(_own(data.get(FAILURES)), record, str(record.reference)))
            / float(record.replicates * len(record.reported(str(record.reference))))
        ),
        "subject_failures": lambda data: float(
            failures.missing_fits(data.get(FAILURES), record, subject)
        ),
        "n": lambda data: float(record.n),
        "independent_tests_total": lambda data: count(data["performance"]),
        "independent_tests_passed": lambda data: float(data["performance"]["passed"].sum()),
        "subject_tests_total": lambda data: count(_subject(data["performance"], subject)),
        "subject_tests_passed": lambda data: float(
            _subject(data["performance"], subject)["passed"].sum()
        ),
        "paired_tests_total": lambda data: count(data["equivalence"]),
        "property_cells_total": lambda data: count(_scored(data["properties"])),
        # Both columns, not just the row's own.  A property whose claim needs more than one
        # cell -- ``crossfit_overfitting``, whose coverage-gain clause is about the pair --
        # can have every row pass its own rule while the joint clause fails, and a headline
        # reading only ``passed`` would publish "14/14 cells pass" over exactly that.
        "property_cells_passed": lambda data: float(
            (
                _scored(data["properties"])["passed"]
                & _scored(data["properties"])["property_passed"]
            ).sum()
        ),
        "property_cells_reported": lambda data: count(_diagnostic(data["properties"])),
        "min_coverage_ci_lower": lambda data: float(data["performance"]["coverage_ci_lower"].min()),
        "min_coverage": lambda data: float(data["performance"]["coverage"].min()),
        "min_se_ratio_ci_lower": lambda data: float(data["performance"]["se_ratio_ci_lower"].min()),
        "max_se_ratio_ci_upper": lambda data: float(data["performance"]["se_ratio_ci_upper"].max()),
        "max_se_ratio_resolution": lambda data: float(
            data["performance"]["se_ratio_resolution"].max()
        ),
        "max_standardized_bias": lambda data: float(
            data["performance"]["standardized_bias"].abs().max()
        ),
        "max_rmse_ratio_upper": lambda data: float(data["equivalence"]["rmse_ratio_upper"].max()),
        "min_coverage_difference_lower": lambda data: float(
            data["equivalence"]["coverage_difference_lower"].min()
        ),
        "max_calibration_excess_upper": lambda data: float(
            data["equivalence"]["calibration_excess_upper"].max()
        ),
        "max_margin_utilization": lambda data: float(
            data["equivalence"]["margin_utilization"].max()
        ),
        "cells_with_se_ratio_below_one": lambda data: float(
            (data["summary"]["se_ratio"] < 1.0).sum()
        ),
        "cells_with_coverage_below_nominal": lambda data: float(
            (data["summary"]["coverage"] < 1.0 - record.margins.alpha).sum()
        ),
        "summary_cells": lambda data: count(data["summary"]),
    }


def _convergence_aggregates(
    record: StudyRecord,
) -> dict[str, Callable[[Mapping[str, pd.DataFrame]], float]]:
    """What the property rows record about the targeting loop, for a study that records it.

    A study that names ``CONVERGENCE_SUMMARY`` in its property module writes ``nonconverged_fits``
    and ``max_rounds`` into ``properties.csv``.  The sum counts a fit once for each cell that
    reads it, so a fit shared by several cells is counted by each.

    Parameters
    ----------
    record : StudyRecord
        The study whose property rows are read.

    Returns
    -------
    dict
        Empty for a study whose property module declares no convergence summary.
    """
    if not hasattr(record.properties(), "CONVERGENCE_SUMMARY"):
        return {}
    return {
        "property_rows_nonconverged": lambda data: float(
            (data["properties"]["nonconverged_fits"] > 0).sum()
        ),
        "property_nonconverged_fits": lambda data: float(
            data["properties"]["nonconverged_fits"].sum()
        ),
        "property_max_rounds": lambda data: float(data["properties"]["max_rounds"].max()),
    }


def _score_audit_aggregates(
    record: StudyRecord,
) -> dict[str, Callable[[Mapping[str, pd.DataFrame]], float]]:
    """How many fits each side audits, and how many of them miss the shared score bar.

    These three counts were prose.  ``canonical-dr-tmle.md`` typed "Cleverly fails 7 of 2,400
    fits and R ``drtmle`` fails 37" into a reader-facing page, and a later regeneration moved
    the reference count to 36 while the sentence stood.  The count is a measurement, so it
    belongs here with every other measurement a document quotes.

    Only a study whose ``extra_artifacts`` hook writes ``fit-diagnostics.csv`` gains them.
    Both sides audit the identical replications, because the hook derives the two rows of a
    replication from one rule.

    Parameters
    ----------
    record : StudyRecord
        The study whose diagnostics are read.

    Returns
    -------
    dict
        Empty for a study that publishes no fit diagnostics.
    """
    if SCORE_AUDIT_COLUMN not in _fit_diagnostic_columns(record):
        return {}

    def audited(data: Mapping[str, pd.DataFrame], implementation: str) -> pd.DataFrame:
        frame = data[FIT_DIAGNOSTICS]
        return frame.loc[frame["implementation"] == implementation]

    def paired(data: Mapping[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        subject_rows = audited(data, record.implementation)
        reference_rows = None if record.reference is None else audited(data, record.reference)
        for implementation, rows in (
            (record.implementation, subject_rows),
            (record.reference, reference_rows),
        ):
            if rows is None:
                continue
            keys = rows.loc[:, ["scenario", "replicate"]]
            if keys.duplicated().any():
                raise ValueError(f"{implementation} has duplicate score-audit replication keys")
        if reference_rows is not None:
            subject_keys = set(
                subject_rows.loc[:, ["scenario", "replicate"]].itertuples(False, None)
            )
            reference_keys = set(
                reference_rows.loc[:, ["scenario", "replicate"]].itertuples(False, None)
            )
            # A recorded failure leaves its side's fit without a row (RM39a2, RM39b).
            failed = failures.expand(data.get(FAILURES), record)

            def failed_keys(implementation: str) -> set[tuple[str, int]]:
                return set(
                    failed.loc[
                        failed["implementation"] == implementation, ["scenario", "replicate"]
                    ]
                    .astype({"replicate": int})
                    .itertuples(False, None)
                )

            subject_failed = failed_keys(record.implementation)
            reference_failed = failed_keys(str(record.reference))
            if (
                subject_keys | subject_failed != reference_keys | reference_failed
                or subject_keys & subject_failed
                or reference_keys & reference_failed
            ):
                raise ValueError(
                    "the subject and reference score audits are not paired on scenario and "
                    "replicate"
                )
        return subject_rows, reference_rows

    def misses(rows: pd.DataFrame) -> float:
        return float((~rows["score_passed"].astype(bool)).sum())

    def reference_failures(data: Mapping[str, pd.DataFrame]) -> float:
        reference_rows = paired(data)[1]
        if reference_rows is None:
            raise ValueError("a reference score audit was requested without a reference")
        return misses(reference_rows)

    out: dict[str, Callable[[Mapping[str, pd.DataFrame]], float]] = {
        "score_audited_fits": lambda data: float(len(paired(data)[0])),
        "subject_score_failures": lambda data: misses(paired(data)[0]),
    }
    if record.reference is not None:
        out["reference_score_failures"] = reference_failures
    return out


def _mechanism_aggregates(
    record: StudyRecord,
) -> dict[str, Callable[[Mapping[str, pd.DataFrame]], float]]:
    """How often the subject's mechanism sits at a bound, and how far R's mechanism is from it.

    Read from a ``fit-diagnostics.csv`` that carries :data:`MECHANISM_COLUMNS`, one row per
    scenario and primary replication.  ``gn_max_abs_diff`` is the largest gap between the
    reference's mechanism and the subject's over every arm and row of one replication.

    Parameters
    ----------
    record : StudyRecord
        The study whose diagnostics are read.

    Returns
    -------
    dict
        Empty for a study whose ``fit-diagnostics.csv`` lacks those columns, or that has none.
    """
    if not set(MECHANISM_COLUMNS) <= _fit_diagnostic_columns(record):
        return {}

    def rows(data: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return data[FIT_DIAGNOSTICS]

    def off_bound(data: Mapping[str, pd.DataFrame]) -> pd.Series:
        frame = rows(data)
        return frame.loc[frame["rows_at_bound"] == 0, "gn_max_abs_diff"]

    return {
        "mechanism_fits_with_rows_at_bound": lambda data: float(
            (rows(data)["rows_at_bound"] > 0).sum()
        ),
        "mechanism_max_rows_at_bound": lambda data: float(rows(data)["rows_at_bound"].max()),
        "mechanism_max_gap": lambda data: float(rows(data)["gn_max_abs_diff"].max()),
        "mechanism_max_gap_off_bound": lambda data: float(off_bound(data).max()),
    }


def _harness_file(record: StudyRecord) -> str | None:
    """The truth-harness file a study publishes, or ``None`` for a study without one."""
    for filename in (HARNESS_FILE, STRATA_HARNESS_FILE):
        if filename in record.extra_artifacts:
            return filename
    return None


def _harness_columns(record: StudyRecord) -> frozenset[str]:
    """The header of a study's truth harness, or nothing before the study has run."""
    harness_file = _harness_file(record)
    if harness_file is None:
        return frozenset()
    path = record.artifact(harness_file)
    return frozenset(pd.read_csv(path, nrows=0).columns) if path.exists() else frozenset()


def _harness_aggregates(
    record: StudyRecord,
) -> dict[str, Callable[[Mapping[str, pd.DataFrame]], float]]:
    """The mean oracle standard error of each scenario, from the truth harness.

    The oracle standard error is a descriptive column that no verdict reads.  A page that
    compares it with the mean reported standard error still quotes it through here, so the
    number it prints is the one the artefact holds.

    A harness that carries ``plug_in_truth`` (a rule-learner study's paired plug-in fit) also
    gains, per scenario, the mean, the SD and the positive share of ``truth - plug_in_truth``,
    the primary value gain over the plug-in rule: ``value_gain_mean_<scenario>``,
    ``value_gain_sd_<scenario>`` and ``value_gain_positive_share_<scenario>``.  A harness that
    carries a column of :data:`MARGIN_COLUMNS` gains its mean per scenario,
    ``<column>_mean_<scenario>``.

    Parameters
    ----------
    record : StudyRecord
        The study whose harness is read.

    Returns
    -------
    dict
        Empty for a study that publishes no harness.
    """
    if _harness_file(record) is None:
        return {}
    out: dict[str, Callable[[Mapping[str, pd.DataFrame]], float]] = {}
    margins = [column for column in MARGIN_COLUMNS if column in _harness_columns(record)]
    for scenario in record.scenarios:
        for column in margins:

            def margin_mean(
                data: Mapping[str, pd.DataFrame], scenario: str = scenario, column: str = column
            ) -> float:
                rows = _scenario(data[HARNESS], scenario)
                if rows.empty:
                    raise KeyError(f"the harness of {record.slug} has no rows for {scenario!r}")
                return float(rows[column].mean())

            out[f"{column}_mean_{scenario}"] = margin_mean

        def mean_oracle_se(data: Mapping[str, pd.DataFrame], scenario: str = scenario) -> float:
            rows = _scenario(data[HARNESS], scenario)
            if rows.empty:
                raise KeyError(f"the harness of {record.slug} has no rows for {scenario!r}")
            return float(rows["oracle_se"].mean())

        # A harness with one row per parameter (``estimand``) pools several parameters' oracle
        # standard errors, so a single mean would describe none of them.
        if "estimand" not in _harness_columns(record):
            out[f"mean_oracle_se_{scenario}"] = mean_oracle_se
        if "plug_in_truth" not in _harness_columns(record):
            continue

        def gain(data: Mapping[str, pd.DataFrame], scenario: str = scenario) -> np.ndarray:
            rows = _scenario(data[HARNESS], scenario)
            if rows.empty:
                raise KeyError(f"the harness of {record.slug} has no rows for {scenario!r}")
            return rows["truth"].to_numpy(float) - rows["plug_in_truth"].to_numpy(float)

        out[f"value_gain_mean_{scenario}"] = lambda data, gain=gain: float(np.mean(gain(data)))
        out[f"value_gain_sd_{scenario}"] = lambda data, gain=gain: float(np.std(gain(data), ddof=1))
        out[f"value_gain_positive_share_{scenario}"] = lambda data, gain=gain: float(
            np.mean(gain(data) > 0.0)
        )
    return out


def _agreement_aggregates(
    record: StudyRecord,
) -> dict[str, Callable[[Mapping[str, pd.DataFrame]], float]]:
    """Counts and worst gaps of a per-key agreement table, split by the key's bound.

    A key with no verdict is descriptive: it is counted and its gap reported, never passed.
    """
    if AGREEMENT_FILE not in record.extra_artifacts:
        return {}

    def table(data: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return data[AGREEMENT]

    def judged(data: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return table(data).loc[table(data)["verdict"].astype(bool)]

    def descriptive(data: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return table(data).loc[~table(data)["verdict"].astype(bool)]

    def tight(data: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        bound = table(data)["bound"]
        return judged(data).loc[bound.loc[judged(data).index] == bound.min()]

    def loose(data: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        bound = table(data)["bound"]
        return judged(data).loc[bound.loc[judged(data).index] > bound.min()]

    return {
        "agreement_keys_total": lambda data: float(len(table(data))),
        "agreement_keys_judged": lambda data: float(len(judged(data))),
        "agreement_keys_passed": lambda data: float(judged(data)["passed"].astype(bool).sum()),
        "agreement_keys_descriptive": lambda data: float(len(descriptive(data))),
        "agreement_keys_unwitnessed": lambda data: float(
            (~table(data)["witnessed"].astype(bool)).sum()
        ),
        "agreement_tight_bound": lambda data: float(table(data)["bound"].min()),
        "agreement_loose_bound": lambda data: float(table(data)["bound"].max()),
        "max_agreement_gap_tight": lambda data: float(tight(data)["gap_q99"].max()),
        "max_agreement_gap_loose": lambda data: float(loose(data)["gap_q99"].max()),
        "max_agreement_gap_descriptive": lambda data: float(descriptive(data)["gap_q99"].max()),
        "max_agreement_se_gap": lambda data: float(judged(data)["se_gap_q99"].max()),
        "max_initial_gap": lambda data: float(table(data)["initial_gap_max"].max()),
    }


def _scenario(frame: pd.DataFrame, scenario: str) -> pd.DataFrame:
    return frame.loc[frame["scenario"] == scenario]


def _scenario_aggregates(
    record: StudyRecord,
) -> dict[str, Callable[[Mapping[str, pd.DataFrame]], float]]:
    """The same counts restricted to one scenario, for a law-specific observation."""
    out: dict[str, Callable[[Mapping[str, pd.DataFrame]], float]] = {}
    for scenario in record.scenarios:

        def below_one(data: Mapping[str, pd.DataFrame], scenario: str = scenario) -> float:
            subset = _scenario(data["summary"], scenario)
            return float((subset["se_ratio"] < 1.0).sum())

        def below_nominal(data: Mapping[str, pd.DataFrame], scenario: str = scenario) -> float:
            subset = _scenario(data["summary"], scenario)
            return float((subset["coverage"] < 1.0 - record.margins.alpha).sum())

        def cells(data: Mapping[str, pd.DataFrame], scenario: str = scenario) -> float:
            return float(len(_scenario(data["summary"], scenario)))

        out[f"{scenario}_cells_with_se_ratio_below_one"] = below_one
        out[f"{scenario}_cells_with_coverage_below_nominal"] = below_nominal
        out[f"{scenario}_summary_cells"] = cells
    return out


def _ladder_aggregates(
    record: StudyRecord,
) -> dict[str, Callable[[Mapping[str, pd.DataFrame]], float]]:
    """The subsample ladder's rejections split by the side of ``rho``, per ladder cell.

    ``properties.csv`` publishes a ladder cell's two-sided rejection rate, but a separation
    rule of the ``learner-assessment-dose`` study counts only the rejections with ``rho > 1``
    (the SE-too-short side), so a page quotes ``upward_rejections:<family>/<cell>`` and
    ``downward_rejections:<family>/<cell>``, counts of data sets read from
    ``property-replicates.parquet``. A rung cell (``__top`` or ``__small``) also gains
    ``mean_log_rho:<family>/<cell>`` and ``sd_log_rho:<family>/<cell>``, the mean and the SD
    (``ddof=1``) of ``log rho`` over its data sets. Only families whose name ends in ``_ladder`` and whose rows
    hold ``rho`` as the estimate gain them.
    """
    out: dict[str, Callable[[Mapping[str, pd.DataFrame]], float]] = {}
    for family, cells in record.property_cells.items():
        if not family.endswith("_ladder"):
            continue
        for cell in cells:

            def side(
                data: Mapping[str, pd.DataFrame],
                family: str = family,
                cell: str = cell,
                *,
                upward: bool,
            ) -> float:
                rows = data["property_replicates"]
                rows = rows.loc[(rows["property"] == family) & (rows["cell"] == cell)]
                rejected = rows["rejected"].astype(bool)
                beyond = rows["estimate"] > 1.0 if upward else rows["estimate"] < 1.0
                return float((rejected & beyond).sum())

            out[f"upward_rejections:{family}/{cell}"] = lambda data, side=side: side(
                data, upward=True
            )
            out[f"downward_rejections:{family}/{cell}"] = lambda data, side=side: side(
                data, upward=False
            )
            if not cell.endswith(("__top", "__small")):
                continue

            def log_rho(
                data: Mapping[str, pd.DataFrame],
                family: str = family,
                cell: str = cell,
                *,
                spread: bool,
            ) -> float:
                rows = data["property_replicates"]
                rows = rows.loc[(rows["property"] == family) & (rows["cell"] == cell)]
                values = np.log(rows["estimate"].to_numpy(dtype=float))
                return float(np.std(values, ddof=1) if spread else np.mean(values))

            out[f"mean_log_rho:{family}/{cell}"] = lambda data, log_rho=log_rho: log_rho(
                data, spread=False
            )
            out[f"sd_log_rho:{family}/{cell}"] = lambda data, log_rho=log_rho: log_rho(
                data, spread=True
            )
    return out


def targeting_displacement(record: StudyRecord) -> float:
    """The least untargeted displacement a study's targeting-necessity pairs must reach.

    A properties module names it ``TARGETING_DISPLACEMENT``.  One whose only necessity is a
    :class:`~tests.studies.evidence.property_verdicts.Necessity` of the targeting family,
    declared before this name was required (``adaptive_iptw_regime_missing_crossfit_properties``),
    carries it as that object's ``threshold``, which is the value its verdicts applied.
    """
    properties = record.properties()
    declared = getattr(properties, "TARGETING_DISPLACEMENT", None)
    if declared is not None:
        return float(declared)
    necessity = getattr(properties, "NECESSITY", None)
    if (
        not isinstance(necessity, property_verdicts.Necessity)
        or necessity.family != "targeting_necessity"
    ):
        raise AttributeError(f"{record.slug} declares no targeting displacement")
    return float(necessity.threshold)


def repeat_stability_gated(record: StudyRecord) -> bool:
    """Whether a study's ``repeat_stability`` cells carry a verdict, by their declared roles.

    The X79 studies gate the family against a declared boundary.  ``adaptive-iptw-repeats``
    declares every cell of it a diagnostic, which reports the spread ratio and declares no
    boundary.
    """
    cells = record.properties().declared_cells()
    roles = {cell.role for cell in cells if cell.property == "repeat_stability"}
    return bool(roles - {property_verdicts.DIAGNOSTIC_ROLE})


def thresholds(record: StudyRecord) -> dict[str, float]:
    """Every *declared* number a study's prose may quote, under the name it is declared as.

    The vocabulary above resolves what a study measured.  This resolves what it decided in
    advance, which had the same problem and no gate at all: the rules were restated in prose,
    so moving ``MINIMUM_POWER`` or ``OVERFIT_SE_FLOOR`` left a document asserting a threshold
    the study had not applied, and nothing failed.  Naming them makes the prose resolve
    against the declaration the same way a measured value resolves against an artefact.

    Derived limits are listed as limits rather than as their parts.  A reader checking "the
    interval must lie in [-0.6250, -0.3750]" should not have to compose it from a centre and
    a margin, and the composition is exactly where a hand-typed copy goes wrong.
    """
    margins = record.margins
    declared: dict[str, float] = {
        "margin:confidence_level": margins.confidence_level,
        "margin:alpha": margins.alpha,
        "margin:nominal_coverage": 1.0 - margins.alpha,
        "margin:bootstrap_replicates": float(margins.bootstrap_replicates),
        "margin:standardized_bias": margins.standardized_bias,
        "margin:coverage_floor": margins.coverage_floor,
        "margin:over_coverage_ceiling": margins.over_coverage_ceiling,
        "margin:se_ratio_sanity_lower": margins.se_ratio_sanity[0],
        "margin:se_ratio_sanity_upper": margins.se_ratio_sanity[1],
        "margin:calibration_se_ratio_lower": margins.calibration_se_ratio[0],
        "margin:calibration_se_ratio_upper": margins.calibration_se_ratio[1],
        "margin:calibration_coverage_lower": margins.calibration_coverage[0],
        "margin:calibration_coverage_upper": margins.calibration_coverage[1],
        "margin:type_i_ceiling": margins.alpha + margins.type_i_margin,
        "margin:paired_difference": margins.paired_difference,
        "margin:rmse_noninferiority": margins.rmse_noninferiority,
        "margin:coverage_noninferiority": margins.coverage_noninferiority,
        "margin:calibration_noninferiority": margins.calibration_noninferiority,
        "margin:minimum_power": property_verdicts.MINIMUM_POWER,
        "margin:root_n_slope": property_verdicts.ROOT_N_SLOPE,
        "margin:root_n_slope_lower": (
            property_verdicts.ROOT_N_SLOPE - property_verdicts.ROOT_N_SLOPE_MARGIN
        ),
        "margin:root_n_slope_upper": (
            property_verdicts.ROOT_N_SLOPE + property_verdicts.ROOT_N_SLOPE_MARGIN
        ),
        "margin:excluded_slope": property_verdicts.EXCLUDED_SLOPE,
    }
    if "crossfit_overfitting" in record.property_cells:
        declared.update(
            {
                "margin:overfit_se_floor": property_verdicts.OVERFIT_SE_FLOOR,
                "margin:overfit_control_ceiling": property_verdicts.OVERFIT_SE_CONTROL_CEILING,
                "margin:overfit_coverage_gain": property_verdicts.OVERFIT_COVERAGE_GAIN,
            }
        )
    if "clustered_inference" in record.property_cells:
        declared.update(
            {
                "margin:iid_control_se_ceiling": (
                    property_verdicts.CLUSTER_ROBUST_CONTROL_SE_CEILING
                ),
                "margin:clustered_coverage_gain": property_verdicts.CLUSTERED_COVERAGE_GAIN,
            }
        )
    if property_verdicts.UNION_MODEL_FAMILIES.intersection(record.property_cells):
        low, high = property_verdicts.UNION_MODEL_SE_BAND
        declared["margin:union_model_se_lower"] = low
        declared["margin:union_model_se_upper"] = high
    if "selector_necessity" in record.property_cells:
        # Through the record, not by name: this constant belongs to the study that declares
        # the cells, unlike the overfitting margins above, which are shared across families
        # and genuinely live in one module.  ``test_method_evidence`` reads it the same way,
        # so the two cannot come to disagree about which module owns it.
        declared["margin:selector_rmse_ratio"] = record.properties().SELECTOR_RMSE_RATIO
    if "repeat_stability" in record.property_cells and repeat_stability_gated(record):
        declared["margin:repeat_spread_ratio"] = record.properties().MAX_REPEAT_SPREAD_RATIO
    # Off the declared cells, like the three blocks above, rather than off ``hasattr`` on the
    # module.  A duck-typed guard publishes a threshold because a constant happens to be
    # importable, which is a fact about a file rather than about what the study claims -- and
    # it goes quiet the day the constant is renamed, taking the published row with it.
    # A noise control is the band's negative arm. A study that declines the exact-efficiency
    # ratio may instead declare only the direct shrunken-SE mutation for calibration.
    calibration_cells = record.property_cells.get("interval_calibration", ())
    has_noise_control = any(cell.endswith("noise_control") for cell in calibration_cells)
    has_shrunken_se_control = any(
        cell.endswith("shrunken_se_control") for cell in calibration_cells
    )
    if has_noise_control or (has_shrunken_se_control and not record.calibration_efficiency_ratio):
        properties = record.properties()
        # ``None`` declares a shrunken-SE control that mutates the estimator rather than
        # scaling its SE by a factor (``targeting_curves_properties``): no factor to publish.
        if properties.SHRUNKEN_SE_FACTOR is not None:
            declared["margin:shrunken_se_factor"] = properties.SHRUNKEN_SE_FACTOR
        if record.calibration_efficiency_ratio and has_noise_control:
            low, high = properties.EFFICIENCY_RATIO_BAND
            declared.update(
                {
                    "margin:efficiency_ratio_lower": low,
                    "margin:efficiency_ratio_upper": high,
                }
            )
    displaced = set(record.property_cells) - record.bias_row_families
    if {"targeting_necessity", "stratum_targeting_necessity"} & displaced:
        declared["margin:targeting_displacement"] = targeting_displacement(record)
    if "fold_locality" in record.property_cells:
        declared["margin:fold_locality_displacement"] = (
            record.properties().FOLD_LOCALITY_DISPLACEMENT
        )
    if "missingness_necessity" in record.property_cells:
        declared["margin:missingness_displacement"] = record.properties().MISSINGNESS_DISPLACEMENT
    if "response_mask_necessity" in record.property_cells:
        declared["margin:response_mask_displacement"] = (
            record.properties().RESPONSE_MASK_DISPLACEMENT
        )
    # Two studies use the family name.  The DR-TMLE studies compare a closed score with the
    # initial score, and their cells end in ``closed_score``.  A study with a corrected and an
    # uncorrected arm publishes the displacement of the pair instead.
    correction_cells = record.property_cells.get("correction_necessity", ())
    if any(cell.endswith("__closed_score") for cell in correction_cells):
        properties = record.properties()
        declared.update(
            {
                "margin:correction_score_ratio": properties.CORRECTION_SCORE_RATIO,
                "margin:uncorrected_score_floor": properties.UNCORRECTED_SCORE_FLOOR,
            }
        )
    elif correction_cells:
        declared["margin:correction_displacement"] = record.properties().CORRECTION_DISPLACEMENT
    if displaced & {
        "atom_necessity",
        "classifier_split",
        "branch_necessity",
        "cap_necessity",
        "density_necessity",
        "image_necessity",
        "jacobian_necessity",
        "ratio_necessity",
        "rule_necessity",
        "repeated_outcome_necessity",
        "outcome_history_necessity",
        "full_history_necessity",
        "bound_necessity",
    }:
        declared["margin:necessity_displacement"] = record.properties().NECESSITY_DISPLACEMENT
    # X33's binding witness: the floor each of its two shares must reach.  ``isotonic-binding``
    # names its share family the same and declares its floors in ``SHARE_FLOORS`` instead.
    if "binding_witness" in record.property_cells and hasattr(record.properties(), "WITNESS_SHARE"):
        declared["margin:witness_share"] = record.properties().WITNESS_SHARE
    # X33's failure rule: the largest share of unconverged fits a gated cell may carry.
    if hasattr(record.properties(), "UNCONVERGED_SHARE"):
        declared["margin:unconverged_share"] = record.properties().UNCONVERGED_SHARE
    if "policy_necessity" in displaced:
        declared["margin:policy_displacement"] = record.properties().POLICY_DISPLACEMENT
    if "inverse_necessity" in record.property_cells:
        declared["margin:inverse_displacement"] = record.properties().INVERSE_DISPLACEMENT
    if "preimage_necessity" in record.property_cells:
        declared["margin:preimage_displacement"] = record.properties().PREIMAGE_DISPLACEMENT
    if "weight_necessity" in record.property_cells:
        declared["margin:weight_displacement"] = record.properties().WEIGHT_DISPLACEMENT
    if "learner_weight_necessity" in record.property_cells:
        declared["margin:learner_weight_displacement"] = (
            record.properties().LEARNER_WEIGHT_DISPLACEMENT
        )
    if "categorical_probability_necessity" in displaced:
        declared["margin:categorical_probability_displacement"] = (
            record.properties().CATEGORICAL_PROBABILITY_DISPLACEMENT
        )
    if "projection_necessity" in record.property_cells:
        declared["margin:projection_displacement"] = record.properties().PROJECTION_DISPLACEMENT
    # Its own entry rather than a second reader of the one above.  The two families are gated
    # on separate displacements computed from separate arms, and a page that published one
    # threshold for both would describe one of them wrongly however the numbers happened to
    # compare.
    if (
        "survival_recursion_necessity" in record.property_cells
        or "competing_risk_recursion_necessity" in record.property_cells
    ):
        declared["margin:recursion_displacement"] = record.properties().RECURSION_DISPLACEMENT
    # A ``bound:`` name is neither a margin nor a measurement.  It is the exact standard
    # deviation of an estimand's efficient influence curve under the study's declared law,
    # divided by the square root of the study's own size, so a section can print it beside
    # the ``mean_std_error`` its artefacts record for the same estimand.  That comparison is
    # what settles a disagreement between two implementations.  Two implementations
    # reporting the same number establishes only that they agree.
    for estimand, deviation in sorted(record.efficiency_bounds.items()):
        sizes = {
            record.n_of(scenario)
            for scenario, names in record.scenarios.items()
            if estimand in names
        } or {record.n}
        if len(sizes) > 1:
            raise ValueError(
                f"{record.slug}: the bound of {estimand} is reported by scenarios of sizes "
                f"{sorted(sizes)}, so one bound cannot be published"
            )
        declared[f"bound:{estimand}_standard_error"] = float(deviation) / math.sqrt(sizes.pop())
    # Each side's fitting-failure bound that the committed run applied, and the failed fits it
    # allows per cell.  A record declares its bound for the next run; the page describes the
    # committed run, so it quotes the bound once a run's manifest records it.
    applied = failures.applied_bounds(record.artifact("manifest.json"))
    for side, implementation in (
        ("reference", record.reference),
        ("subject", record.implementation),
    ):
        if implementation is not None and implementation in applied:
            declared[f"margin:{side}_failure_bound"] = applied[implementation]
            declared[f"margin:{side}_failures_allowed"] = float(
                failures.allowance(applied[implementation], record.replicates)
            )
    return declared


def quantities(record: StudyRecord) -> dict[str, Callable[[Mapping[str, pd.DataFrame]], float]]:
    declared = thresholds(record)
    return {
        **_aggregates(record),
        **_scenario_aggregates(record),
        **_ladder_aggregates(record),
        **_convergence_aggregates(record),
        **_score_audit_aggregates(record),
        **_mechanism_aggregates(record),
        **_harness_aggregates(record),
        **_agreement_aggregates(record),
        **{name: (lambda data, value=value: value) for name, value in declared.items()},
    }


def value(record: StudyRecord, name: str, data: Mapping[str, pd.DataFrame] | None = None) -> float:
    """Resolve one quantity name against the committed artefacts.

    Two forms.  A bare name is an aggregate from :func:`quantities`.  A reference of the form
    ``properties[double_robustness/both_wrong]:bias`` selects one artefact row by its key
    columns and reads one column, which covers every per-cell number a document can quote
    without a per-study list of them.
    """
    data = load(record) if data is None else data
    match = _REFERENCE.match(name)
    if match is None:
        table = quantities(record)
        if name not in table:
            raise KeyError(
                f"{name!r} is not a known quantity for {record.slug}; "
                f"known aggregates are {sorted(table)}"
            )
        return float(table[name](data))

    artifact = match.group("artifact")
    known = {
        **ARTIFACTS,
        **OPTIONAL_ARTIFACTS,
        ACCOUNTING: (failures.ACCOUNTING, ACCOUNTING_KEYS),
        SUPPLEMENT: (SUPPLEMENT_FILE, SUPPLEMENT_KEYS),
        PRINTED: (PRINTED_FILE, ("column",)),
        SIZING: (SIZING_FILE, ()),
    }
    if artifact not in known or artifact not in data:
        raise KeyError(
            f"{name!r} names artefact {artifact!r}, which {record.slug} does not publish; "
            f"it publishes {sorted(set(known) & set(data))}"
        )
    keys = [part for part in match.group("keys").split("/") if part]
    if artifact == PRINTED:
        return _printed_value(name, keys, match.group("column"), data[artifact])
    if artifact == SIZING:
        return _sizing_value(name, keys, match.group("column"), data[artifact])
    _, key_columns = known[artifact]
    if len(keys) != len(key_columns):
        raise KeyError(f"{name!r} gives {len(keys)} keys but {artifact} is keyed by {key_columns}")
    column = match.group("column")
    reduce = next(
        (
            (suffix, how)
            for suffix, how in AGGREGATE_SUFFIXES.items()
            if column.endswith(suffix) and len(column) > len(suffix)
        ),
        None,
    )
    if reduce is not None:
        column = column[: -len(reduce[0])]
    frame = data[artifact]
    selected = frame
    for key_column, key in zip(key_columns, keys, strict=True):
        text = selected[key_column].astype(str)
        if reduce is not None:
            selected = selected.loc[
                text.map(lambda found, key=key: fnmatch.fnmatchcase(found, key))
            ]
        else:
            selected = selected.loc[text == key]
    if column not in selected.columns:
        raise KeyError(f"{artifact} has no column {column!r}")
    if reduce is not None:
        if selected.empty:
            raise KeyError(f"{name!r} selects no row of {artifact}")
        return reduce[1](selected[column])
    if len(selected) != 1:
        raise KeyError(f"{name!r} selects {len(selected)} rows of {artifact}, expected exactly one")
    return float(selected.iloc[0][column])


def citation(
    record: StudyRecord,
    name: str,
    data: Mapping[str, pd.DataFrame],
    render: Callable[[float, int | None], str],
) -> str:
    """The text a measured-values table prints for one quantity.

    Every quantity prints as ``render`` writes its value, at the precision the record
    declares for it, except one case.  A statistic of the compared replicates in
    :data:`SELECTION_SUMMARY_FILE` has no value when no replicate was compared: the mean, the
    interval and the RMSEs are NaN, and a number would claim a comparison that did not
    happen.  That case prints :data:`NO_COMPARISON` and no interval.

    Parameters
    ----------
    record : StudyRecord
        The study the table belongs to.
    name : str
        The quantity, in either form :func:`value` reads.
    data : Mapping
        The study's artefacts, as :func:`load` returns them.
    render : callable
        ``render(value, decimals)``, the generator's number format.

    Returns
    -------
    str
        The printed cell.
    """
    match = _REFERENCE.match(name)
    if (
        match is not None
        and match.group("artifact") == SELECTION_SUMMARY
        and match.group("column") in COMPARED_STATISTICS
    ):
        keys = match.group("keys")
        compared = value(record, f"{SELECTION_SUMMARY}[{keys}]:compared_replicates", data)
        if compared == 0:
            return NO_COMPARISON
    return render(value(record, name, data), record.quoted_decimals.get(name))


_NUMBER = re.compile(r"^-?[\d,]+(?:\.(?P<decimals>\d+))?$")

#: A figure small enough that decimals cannot carry it.  Rounding a scientific figure is
#: rounding to *significant* digits rather than to a place, which is why it needs its own
#: pattern rather than a wider decimal one: 4.45e-08 written to four decimals is ``0.0000``,
#: and a table full of zeros is not a rounding of anything a reader can check.
_SCIENTIFIC = re.compile(r"^-?\d(?:\.(?P<mantissa>\d+))?[eE][-+]?\d+$")


def _significant(text: str) -> int | None:
    """Digits after the mantissa's point, or ``None`` if ``text`` is not scientific."""
    match = _SCIENTIFIC.match(text)
    return None if match is None else len(match.group("mantissa") or "")


def matches(printed: str, computed: float) -> bool:
    """Is ``printed`` what ``computed`` rounds to at the precision it was printed to?

    The rule the wrong figure broke: 0.0145269 printed to four decimals is 0.0145, and a
    document may round as far as it likes so long as rounding is what it did.
    """
    text = printed.strip().rstrip("%")
    scale = 100.0 if printed.strip().endswith("%") else 1.0
    figures = _significant(text)
    if figures is not None:
        return float(f"{computed * scale:.{figures}e}") == float(text)
    match = _NUMBER.match(text)
    if match is None:
        raise ValueError(f"{printed!r} is not a number this gate can check")
    decimals = len(match.group("decimals") or "")
    return round(computed * scale, decimals) == float(text.replace(",", ""))


def describe(computed: float, printed: str) -> str:
    text = printed.strip().rstrip("%")
    scale = 100.0 if printed.strip().endswith("%") else 1.0
    figures = _significant(text)
    if figures is not None:
        return f"printed {printed!r}, computed {float(f'{computed * scale:.{figures}e}')!r}"
    match = _NUMBER.match(text)
    decimals = len(match.group("decimals") or "") if match else 6
    return f"printed {printed!r}, computed {round(computed * scale, decimals)!r} (raw {computed!r})"
