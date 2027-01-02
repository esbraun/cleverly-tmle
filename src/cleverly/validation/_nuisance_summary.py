"""The printed summary of the outcome and treatment model check (X89 T3).

One table per kind of model: the models that predict a probability (treatment, recording)
with their discrimination and calibration, and the models that predict a mean with their
fit. Each finding the check makes is a warning; the reading counts them. Super learner
weights and the spread between splits get their own tables when the fit has them. The
numbers are read from the check; nothing here decides a finding.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from .._inference_status import display_status, is_labelled, status_record, supplies_inference
from .._summary import (
    Cell,
    Detail,
    Note,
    Summary,
    SummarySection,
    SummaryTable,
    note,
    short_repr,
    vocabulary,
)
from .._summary._estimates import without_roadmap
from .._summary._render import count_text, pvalue_text
from ..inference.influence import spread_name

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ._weight_calibration import InverseWeightCalibration, InverseWeightTest
    from .nuisance import ModelFinding, NuisanceDiagnostics, NuisanceModelReport

__all__ = [
    "model_words",
    "nuisance_repr",
    "nuisance_summary",
    "report_repr",
    "weight_calibration_repr",
    "weight_calibration_summary",
    "weight_test_repr",
]

#: The smallest learner weight the weights table prints, as the old summary did.
_SMALLEST_WEIGHT = 1e-3

_NAME = re.compile(r"^(?P<stem>[^\[]+)(?:\[(?P<arm>.*)\])?$")


def model_words(name: str) -> str:
    """A model's report name in plain words.

    Parameters
    ----------
    name : str
        The report name, such as ``"propensity"`` or ``"propensity[placebo]"``.

    Returns
    -------
    str
        Such as ``"treatment model"`` or ``"treatment model (arm placebo)"``. An unknown
        name prints as written.
    """
    match = _NAME.match(name)
    if match is None:
        return name
    words = vocabulary.MODEL_NAMES.get(match["stem"], match["stem"])
    return words if match["arm"] is None else f"{words} (arm {match['arm']})"


def _number(value: Any, decimals: int) -> Cell:
    if value is None or not math.isfinite(float(value)):
        return Cell(None, vocabulary.MISSING)
    return Cell(float(value), f"{float(value):.{decimals}f}")


def _metric_table(
    models: list[NuisanceModelReport], columns: Any, title: str
) -> SummaryTable | None:
    if not models:
        return None
    rows = tuple(
        (
            Cell(model.name, model_words(model.name)),
            *(_number(model.metrics.get(key), 4) for key in columns),
        )
        for model in models
    )
    return SummaryTable(("model", *columns.values()), rows, title=title)


def _learner_table(check: NuisanceDiagnostics) -> SummaryTable | None:
    rows = tuple(
        (
            Cell(model.name, model_words(model.name)),
            Cell(learner, learner),
            Cell(float(weight), f"{weight:.3f}"),
        )
        for model in check.models
        for learner, weight in model.learner_weights.items()
        if weight > _SMALLEST_WEIGHT
    )
    if not rows:
        return None
    return SummaryTable(("model", "learner", "weight"), rows, title=vocabulary.LEARNER_TABLE)


def _spread_label(check: NuisanceDiagnostics) -> str:
    return vocabulary.SPREAD_LABELS[spread_name("std_err", check.inference)]


def _spread_table(check: NuisanceDiagnostics) -> SummaryTable | None:
    if not check.repeat_spread:
        return None
    rows = tuple(
        (
            Cell(row.estimand, row.estimand),
            Cell(row.n_repeats, count_text(row.n_repeats)),
            _number(row.standard_deviation, 4),
            _number(row.reported_standard_error, 4),
            _number(row.ratio_to_standard_error, 2),
        )
        for row in check.repeat_spread
    )
    columns = ("estimate", "splits", "SD between splits", _spread_label(check), "ratio")
    return SummaryTable(columns, rows, title=vocabulary.SPREAD_TABLE)


def _tables(check: NuisanceDiagnostics) -> list[SummaryTable]:
    probability = [model for model in check.models if model.kind == "probability"]
    regression = [model for model in check.models if model.kind != "probability"]
    found = [
        _metric_table(probability, vocabulary.PROBABILITY_COLUMNS, vocabulary.PROBABILITY_TABLE),
        _metric_table(regression, vocabulary.REGRESSION_COLUMNS, vocabulary.REGRESSION_TABLE),
        None if check.weight_calibration is None else _weight_table(check.weight_calibration),
        _learner_table(check),
        _spread_table(check),
    ]
    tables = [table for table in found if table is not None]
    if not tables:
        tables = [SummaryTable(("models",), ((Cell(None, "none reported"),),))]
    return tables


def _finding_note(finding: ModelFinding) -> Note:
    texts = vocabulary.NOTE_TEXTS
    numbers = finding.numbers
    if finding.code in ("separation", "recording_separation"):
        text = texts[finding.code].format(auc=f"{numbers['auc']:.3f}")
    elif finding.code == "mean_only":
        text = texts["mean_only"].format(
            model=model_words(finding.model.name), share=f"{numbers['share']:.0%}"
        )
    elif finding.code == "weak_outcome_model":
        text = texts["weak_outcome_model"].format(r2=f"{numbers['r2']:.3f}")
    elif finding.code == "inverse_weight_finding":
        text = _weight_finding_text(finding.model, numbers["level"])  # type: ignore[arg-type]
    else:
        extra = ""
        if math.isfinite(numbers["auc"]):
            extra += f", AUC {numbers['auc']:.3f}"
        if math.isfinite(numbers["weight"]):
            extra += f", largest uncapped weight {numbers['weight']:.3g}"
        text = texts["calibration_finding"].format(
            model=model_words(finding.model.name),
            observed=numbers["observed"],
            direction=vocabulary.CALIBRATION_DIRECTIONS[numbers["extreme"]],
            slope=f"{numbers['slope']:.2f}",
            level=numbers["level"],
            low=f"{numbers['low']:.2f}",
            high=f"{numbers['high']:.2f}",
            extra=extra,
            noise=vocabulary.CALIBRATION_NOISE if numbers["extreme"] else "",
        )
    return note(finding.code, text)


def _calibration_note(check: NuisanceDiagnostics) -> Note | None:
    from .nuisance import _level_label

    probability = [model for model in check.models if model.kind == "probability"]
    # A conditional-mean report enters the note only when it carries a tested slope, the
    # point-treatment outcome regression of a continuous or bounded outcome.
    regression = [
        model
        for model in check.models
        if model.kind == "conditional mean"
        and ("calibration_slope" in model.metrics or model.calibration_omission is not None)
    ]
    if not probability and not regression:
        return None
    if check.evaluation == "in_sample":
        sentences = [vocabulary.CALIBRATION_IN_SAMPLE]
        exact = [model_words(model.name) for model in probability if model.slope_one_in_sample]
        if exact:
            sentences.append(
                vocabulary.CALIBRATION_SLOPE_ONE[len(exact) > 1].format(
                    models=" and ".join(exact), one=1
                )
            )
    else:
        sentences = []
        if probability:
            sentences.append(vocabulary.CALIBRATION_OUT_OF_FOLD.format(one=1))
        if regression:
            sentences.append(vocabulary.CALIBRATION_OUT_OF_FOLD_REGRESSION.format(one=1))
        tested = check._family_size
        if check._calibration_tested:
            sentences.append(
                vocabulary.CALIBRATION_RULE.format(
                    level=_level_label(tested),
                    zero=0,
                    one=1,
                    tested=tested,
                    models="model" if tested == 1 else "models",
                )
            )
    sentences.extend(
        vocabulary.CALIBRATION_MISSING.format(
            model=model_words(model.name), reason=without_roadmap(model.calibration_omission)
        )
        for model in (*probability, *regression)
        if model.calibration_omission is not None
    )
    return note(
        "calibration", vocabulary.NOTE_TEXTS["calibration"].format(sentences=" ".join(sentences))
    )


def _selection_note(check: NuisanceDiagnostics) -> Note | None:
    from ..estimators.ctmle import CTMLESelection

    selection = check.selection
    if selection is None:
        return None
    if isinstance(selection, CTMLESelection):
        more = ""
        if selection.stopped_at is not None:
            more += vocabulary.SELECTION_STOPPED.format(stopped=selection.stopped_at + 1)
        if selection.final is not None:
            more += vocabulary.SELECTION_FINAL.format(final=selection.final + 1)
        sentence = vocabulary.SELECTION_SENTENCE.format(
            selected=selection.selected + 1,
            count=len(selection.path),
            estimand=selection.estimand,
            more=more,
        )
    else:
        sentence = without_roadmap(selection.describe()).rstrip(".") + "."
    return note("selection", vocabulary.NOTE_TEXTS["selection"].format(sentence=sentence))


def _notes(check: NuisanceDiagnostics) -> list[Note]:
    texts = vocabulary.NOTE_TEXTS
    notes = [_finding_note(finding) for finding in check._findings()]
    for model in check.weak_treatment_models:
        notes.append(
            note(
                "weak_treatment_model",
                texts["weak_treatment_model"].format(auc=f"{model.metrics['auc']:.3f}"),
            )
        )
    calibration = _calibration_note(check)
    if calibration is not None:
        notes.append(calibration)
    if check._working_model:
        notes.append(note("collaborative_model", texts["collaborative_model"]))
    if check.treatment_role == "declared_treatment_law":
        notes.append(note("declared_treatment", texts["declared_treatment"]))
    if check.representers and check.treatment_omission is not None:
        notes.append(note("representer_only", texts["representer_only"]))
    elif check.treatment_omission is not None:
        notes.append(note("classifier_ratio", texts["classifier_ratio"]))
    notes.extend(representer_notes(check.representers))
    if check.weight_calibration is not None:
        notes.extend(_weight_notes(check.weight_calibration, findings=False))
    if is_labelled(display_status(check.inference)):
        sentences = status_record(check.inference).plain_reason
        if not supplies_inference(check.inference):
            sentences = f"{vocabulary.NO_INTERVAL} {sentences}"
        notes.append(note("fit_status", texts["fit_status"].format(sentences=sentences)))
    selection = _selection_note(check)
    if selection is not None:
        notes.append(selection)
    if check.repeat_spread:
        notes.append(note("split_ratio", texts["split_ratio"].format(label=_spread_label(check))))
    return _merged(notes)


def _merged(notes: list[Note]) -> list[Note]:
    """One note per code: the findings of several models of one kind, joined in order.

    A fit with several nuisance models, such as a mediation fit, can raise the same finding on
    more than one of them, and a summary holds one note per code.
    """
    texts: dict[str, list[str]] = {}
    for item in notes:
        texts.setdefault(item.code, []).append(item.text)
    return [note(code, " ".join(parts)) for code, parts in texts.items()]


def _reading(check: NuisanceDiagnostics) -> str:
    count = len(check.findings)
    if not count:
        return vocabulary.MODEL_READINGS["clear"]
    return vocabulary.MODEL_READINGS["findings"].format(
        count=count, findings="finding" if count == 1 else "findings"
    )


def _details(check: NuisanceDiagnostics) -> list[SummarySection]:
    omissions = vocabulary.MODEL_OMISSIONS
    lines = []
    if check.selection is None and check.selection_omission is not None:
        lines.append(
            omissions["selection"].format(reason=without_roadmap(check.selection_omission))
        )
    if check.outcome_omission is not None:
        lines.append(omissions["outcome"].format(reason=without_roadmap(check.outcome_omission)))
    if check.treatment_omission is not None:
        lines.append(
            omissions["treatment"].format(reason=without_roadmap(check.treatment_omission))
        )
    lines.extend(
        omissions["folds"].format(
            model=model_words(model.name),
            folds=", ".join(str(fold) for fold in model.omitted_folds),
            reason=without_roadmap(model.fold_omission),
        )
        for model in check.models
        if model.fold_omission is not None
    )
    if check.n_repeats > 1 and check.repeat_spread_omission is not None:
        lines.append(
            omissions["spread"].format(reason=without_roadmap(check.repeat_spread_omission))
        )
    if check.weight_calibration_omission is not None:
        lines.append(
            omissions["weights"].format(reason=without_roadmap(check.weight_calibration_omission))
        )
    if not lines:
        lines.append(vocabulary.MODEL_NOTHING_OMITTED)
    return [SummarySection(vocabulary.SECTION_DETAILS, tuple(lines))]


def nuisance_summary(check: NuisanceDiagnostics, detail: Detail) -> Summary:
    """The printed summary of the outcome and treatment model check.

    Parameters
    ----------
    check : NuisanceDiagnostics
        The check.
    detail : {"short", "full"}
        ``"full"`` adds what the fit could not report and why.

    Returns
    -------
    Summary
        The summary.
    """
    result = "warning" if check.findings else "descriptive"
    header = [
        (vocabulary.MODELS, count_text(len(check.models))),
        (vocabulary.PREDICTIONS, vocabulary.EVALUATION_WORDS[check.evaluation]),
    ]
    if check.n_repeats > 1:
        header.append(
            (
                vocabulary.SPLIT_SHOWN,
                vocabulary.SPLIT_OF.format(split=check.reported_repeat, total=check.n_repeats),
            )
        )
    header.append((vocabulary.RESULT, vocabulary.CHECK_RESULTS[result]))
    return Summary.build(
        title=vocabulary.MODEL_TITLE,
        header=header,
        tables=_tables(check),
        notes=_notes(check),
        reading=_reading(check),
        sections=_details(check) if detail == "full" else (),
    )


def nuisance_repr(check: NuisanceDiagnostics) -> str:
    """A one-line repr of the model check.

    Parameters
    ----------
    check : NuisanceDiagnostics
        The check.

    Returns
    -------
    str
        Such as ``NuisanceDiagnostics(2 models, out of fold, no pass or fail)``.
    """
    result = "warning" if check.findings else "descriptive"
    return short_repr(
        "NuisanceDiagnostics",
        [
            ("", f"{len(check.models)} models"),
            ("", vocabulary.EVALUATION_WORDS[check.evaluation]),
            ("", vocabulary.CHECK_RESULTS[result]),
        ],
    )


def report_repr(model: NuisanceModelReport) -> str:
    """A one-line repr of one model's report.

    Parameters
    ----------
    model : NuisanceModelReport
        The report.

    Returns
    -------
    str
        Such as ``NuisanceModelReport(treatment model, AUC=0.597, Brier score=0.242)``.
    """
    columns = (
        vocabulary.PROBABILITY_COLUMNS
        if model.kind == "probability"
        else vocabulary.REGRESSION_COLUMNS
    )
    facts: list[tuple[str, Any]] = [("", model_words(model.name))]
    for key, label in list(columns.items())[:2]:
        value = model.metrics.get(key)
        if value is not None and math.isfinite(value):
            facts.append((label, f"{value:.3f}"))
    return short_repr("NuisanceModelReport", facts)


def representer_notes(rows: Any) -> list[Note]:
    """The notes a Riesz fit's representer rows add to a model check (plan 6.5).

    Parameters
    ----------
    rows : tuple of RepresenterRow
        The check's representer rows.

    Returns
    -------
    list of Note
        Nothing for a fit of another method.
    """
    if not rows:
        return []
    texts = vocabulary.NOTE_TEXTS
    largest = max(row.max_abs for row in rows)
    share = min(row.ess_share for row in rows)
    notes = [
        note(
            "representer",
            texts["representer"].format(largest=f"{largest:.3g}", share=f"{share:.2f}"),
        )
    ]
    flag = representer_flag(rows)
    if flag is not None:
        notes.append(note("representer_flag", flag))
    return notes


def representer_flag(rows: Any) -> str | None:
    """The one finding a Riesz fit's flagged representer rows add, or ``None``.

    :attr:`NuisanceDiagnostics.findings` lists it, so the reading counts it and the
    ``representer_flag`` warning prints it.

    Parameters
    ----------
    rows : tuple of RepresenterRow
        The check's representer rows.

    Returns
    -------
    str or None
        A sentence per extreme or unimproved row, or ``None`` when no row is flagged.
    """
    sentences = []
    for row in rows:
        where = f"member {row.member}, stage {row.stage}" + (
            f" of regimen {row.regimen}" if row.regimen is not None else ""
        )
        if row.extreme:
            sentences.append(
                f"The representer of {where} has extreme weights (largest {row.max_abs:.3g}, "
                f"effective share {row.ess_share:.2f}, one row's share {row.leverage:.2f})."
            )
        if row.loss_improved is False:
            sentences.append(
                f"The held-out Riesz loss of {where} does not improve on the zero representer "
                "or the cell column alone, so the learned representer may not fit its functional."
            )
    if not sentences:
        return None
    return vocabulary.NOTE_TEXTS["representer_flag"].format(sentences=" ".join(sentences))


# ------------------------------------------------------------------ inverse-weight calibration


def _weight_table(reading: InverseWeightCalibration) -> SummaryTable | None:
    if not reading.tests:
        return None
    columns = vocabulary.WEIGHT_COLUMNS
    rows = []
    for test in reading.tests:
        largest = test.largest
        rows.append(
            (
                Cell(test.name, model_words(test.name)),
                _number(test.statistic, 2),
                Cell(test.df, str(test.df)) if test.df else Cell(None, vocabulary.MISSING),
                Cell(test.p_value, pvalue_text(test.p_value))
                if math.isfinite(test.p_value)
                else Cell(None, vocabulary.MISSING),
                Cell(
                    test.reference,
                    vocabulary.MISSING
                    if test.reference is None
                    else vocabulary.WEIGHT_REFERENCE_WORDS[test.reference],
                ),
                _number(None if largest is None else largest.z, 2),
                _number(test.chi_square_error, 4),
                _number(test.chi_square_error_null, 4),
                _number(test.clipped_share, 3),
            )
        )
    return SummaryTable(("model", *columns.values()), tuple(rows), title=vocabulary.WEIGHT_TABLE)


def _weight_finding_text(test: InverseWeightTest, level: float) -> str:
    if test.contradictions:
        return vocabulary.WEIGHT_CONTRADICTION.format(
            model=model_words(test.name), count=count_text(test.contradictions)
        )
    largest = test.largest
    where = (
        ""
        if largest is None
        else vocabulary.WEIGHT_FINDING_WHERE.format(
            z=f"{largest.z:.2f}", lower=f"{largest.lower:.3g}", upper=f"{largest.upper:.3g}"
        )
    )
    by = (
        ""
        if test.reference is None
        else vocabulary.WEIGHT_BY[test.reference].format(draws=f"{test.draws or 0:,}")
    )
    return vocabulary.WEIGHT_FINDING.format(
        model=model_words(test.name),
        statistic=f"{test.statistic:.2f}",
        df=test.df,
        p=pvalue_text(test.p_value),
        by=by,
        level=f"{level:.3g}",
        where=where,
    )


def _weight_notes(reading: InverseWeightCalibration, *, findings: bool = True) -> list[Note]:
    from ._weight_calibration import IW_NOT_PSD

    texts = vocabulary.NOTE_TEXTS
    sentences = [vocabulary.WEIGHT_METHOD.format(one=1, zero=0)]
    if reading.family_size and reading.tested:
        sentences.append(
            vocabulary.WEIGHT_FAMILY.format(
                level=f"{reading.level:.3g}",
                family=reading.family_size,
                models="model" if reading.family_size == 1 else "models",
            )
        )
    if reading.reference == "redraw" and reading.draws is not None:
        sentences.append(
            vocabulary.WEIGHT_REDRAW.format(
                draws=f"{reading.draws:,}",
                resolution=f"{reading.resolution:.2g}",
                seed=reading.seed,
            )
        )
    elif reading.reference == "chi_square_clustered":
        sentences.append(vocabulary.WEIGHT_CHI_SQUARE)
    elif reading.reference == "replicate_f":
        sentences.append(vocabulary.WEIGHT_REPLICATE)
    elif reading.reference == "chi_square_two_phase":
        sentences.append(vocabulary.WEIGHT_TWO_PHASE)
    elif reading.reference == "case_control_bootstrap":
        sentences.append(vocabulary.WEIGHT_CASE_CONTROL_BOOTSTRAP)
    elif reading.reference == "case_control_sandwich":
        sentences.append(vocabulary.WEIGHT_CASE_CONTROL_SANDWICH)
    elif reading.reference is None and reading.tested:
        sentences.append(vocabulary.WEIGHT_NO_REFERENCE)
    if any(test.role == "declared" for test in reading.tests):
        sentences.append(vocabulary.WEIGHT_DECLARED)
    for test in reading.tests:
        if test.omission is None:
            continue
        template = (
            vocabulary.WEIGHT_NOT_PSD if test.omission == IW_NOT_PSD else vocabulary.WEIGHT_UNTESTED
        )
        sentences.append(template.format(model=model_words(test.name), reason=test.omission))
    for test in reading.tests:
        if math.isfinite(test.clipped_share) and test.clipped_share > 0.0:
            sentences.append(
                vocabulary.WEIGHT_CLIPPED.format(
                    low=f"{test.bound[0]:g}",
                    high=f"{test.bound[1]:g}",
                    share=f"{test.clipped_share:.3f}",
                    model=model_words(test.name),
                )
            )
    sentences.extend(
        vocabulary.WEIGHT_ABSENT.format(model=model_words("propensity"), reason=reason)
        for reason in reading.omissions
    )
    # One note for every test that found a breach: a summary holds one note per code, and a
    # longitudinal fit tests the weights of each node and each plan, so several can.
    found_texts = [
        _weight_finding_text(test, reading.level)
        for test in reading.tests
        if findings and test.finding
    ]
    found = [note("inverse_weight_finding", " ".join(found_texts))] if found_texts else []
    return [
        *found,
        note("inverse_weight", texts["inverse_weight"].format(sentences=" ".join(sentences))),
        note(
            "inverse_weight_cannot_show",
            texts["inverse_weight_cannot_show"].format(sentences=" ".join(reading.cannot_show)),
        ),
    ]


def _weight_reading(reading: InverseWeightCalibration) -> str:
    count = sum(test.finding for test in reading.tests)
    if not count:
        return vocabulary.MODEL_READINGS["clear"]
    return vocabulary.MODEL_READINGS["findings"].format(
        count=count, findings="finding" if count == 1 else "findings"
    )


def weight_calibration_summary(reading: InverseWeightCalibration, detail: Detail) -> Summary:
    """The printed summary of an inverse-weight reading.

    Parameters
    ----------
    reading : InverseWeightCalibration
        The reading.
    detail : {"short", "full"}
        ``"full"`` adds each member's groups.

    Returns
    -------
    Summary
        The summary.
    """
    result = "warning" if reading.passed is False else "descriptive"
    header = [
        (vocabulary.MODELS, count_text(len(reading.tests))),
        (vocabulary.PREDICTIONS, vocabulary.EVALUATION_WORDS[reading.evaluation]),
        (
            vocabulary.FAMILY_LEVEL,
            f"{reading.level:.3g}" if reading.family_size else vocabulary.MISSING,
        ),
    ]
    if reading.n_repeats > 1:
        header.append(
            (
                vocabulary.SPLIT_SHOWN,
                vocabulary.SPLIT_OF.format(split=reading.reported_repeat, total=reading.n_repeats),
            )
        )
    header.append((vocabulary.RESULT, vocabulary.CHECK_RESULTS[result]))
    table = _weight_table(reading)
    lines = [
        vocabulary.WEIGHT_GROUP_LINE.format(
            model=model_words(test.name),
            lower=f"{group.lower:.3g}",
            upper=f"{group.upper:.3g}",
            n=count_text(group.n),
            expected=f"{group.expected:.1f}",
            observed=f"{group.observed:.1f}",
            z=f"{group.z:.2f}",
        )
        for test in reading.tests
        for group in test.groups
    ]
    return Summary.build(
        title=vocabulary.INVERSE_WEIGHT_TITLE,
        header=header,
        tables=[
            table
            if table is not None
            else SummaryTable(("models",), ((Cell(None, "none reported"),),))
        ],
        notes=_merged(_weight_notes(reading)),
        reading=_weight_reading(reading),
        sections=(
            [
                SummarySection(
                    vocabulary.WEIGHT_GROUPS, tuple(lines or [vocabulary.WEIGHT_NO_GROUPS])
                )
            ]
            if detail == "full"
            else ()
        ),
    )


def weight_calibration_repr(reading: InverseWeightCalibration) -> str:
    """A one-line repr of an inverse-weight reading.

    Parameters
    ----------
    reading : InverseWeightCalibration
        The reading.

    Returns
    -------
    str
        Such as ``InverseWeightCalibration(2 members, 2 tested, no pass or fail)``.
    """
    result = "warning" if reading.passed is False else "descriptive"
    return short_repr(
        "InverseWeightCalibration",
        [
            ("", f"{len(reading.tests)} members"),
            ("", f"{len(reading.tested)} tested"),
            ("", vocabulary.CHECK_RESULTS[result]),
        ],
    )


def weight_test_repr(test: InverseWeightTest) -> str:
    """A one-line repr of one inverse-weight member.

    Parameters
    ----------
    test : InverseWeightTest
        The member.

    Returns
    -------
    str
        Such as ``InverseWeightTest(propensity[1], Wald=8.12, df=9, p=0.5222)``.
    """
    facts: list[tuple[str, Any]] = [("", test.name)]
    if math.isfinite(test.statistic):
        facts.extend(
            [
                ("Wald", f"{test.statistic:.2f}"),
                ("df", test.df),
                ("p", pvalue_text(test.p_value)),
            ]
        )
    if test.finding:
        facts.append(("", "finding"))
    elif test.omission is not None:
        facts.append(("", "untested" if not test.tested else "no finding"))
    return short_repr("InverseWeightTest", facts)
