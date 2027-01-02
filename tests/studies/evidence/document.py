"""Refresh the measured values a study's document quotes, from the study's own results.

``tests/unit/test_method_evidence.py`` checks that every value in a section's measured table is
what its artefacts produce.  This is the other half: after a regeneration, the table is rewritten
from the artefacts rather than retyped, so the gate is something the numbers satisfy by
construction instead of something a person has to chase.

Run it explicitly after ``regenerate.py``::

    python -m tests.studies.evidence.document

Deliberately not called by the regeneration script.  Editing a reader-facing document is a change
a reviewer should see requested, not a side effect of producing a CSV.
"""

from __future__ import annotations

import argparse
import functools
import math
import re
from collections.abc import Sequence
from typing import Any

import pandas as pd

from tests.studies.evidence import descriptions, property_failures, property_verdicts
from tests.studies.evidence.checkout import refuse_partial
from tests.studies.evidence.claims import citation, load
from tests.studies.evidence.comparison import DESCRIPTIVE_CONCLUSION
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.manifest import write_lines
from tests.studies.evidence.registry import StudyRecord, registered
from tests.studies.evidence.schema import truth_on_inference_scale

MEASURED_COLUMNS = ("quantity", "value", "source")

#: Header cells of each generated table, in the order they are rendered.
ACCURACY_COLUMNS = (
    "law",
    "estimand",
    "what was tested",
    "implementation",
    "bias (99% interval)",
    "coverage",
    "SE ratio",
    "result",
)
AGREEMENT_COLUMNS = (
    "law",
    "estimand",
    "what was compared",
    "paired difference",
    "share of margin used",
    "RMSE ratio bound",
    "coverage difference",
    "comparison kind",
    # The smallest calibration margin the design could have cleared, beside the declared one.
    # A reader cannot tell an unmet claim from an unmeetable one without it.
    "calibration resolution",
    "result",
)
PROPERTY_COLUMNS = (
    "property",
    "cell",
    "role",
    "what was tested",
    "what must hold",
    "measured",
    "result",
)

#: Sentinel comments delimiting a generated block, so ``fill`` can replace it whole.
_OPEN = "<!-- generated: {name} -->"
_CLOSE = "<!-- /generated -->"

_ROW = re.compile(
    r"^\|\s*(?P<quantity>[^|]+?)\s*\|\s*(?P<value>[^|]+?)\s*\|\s*(?P<source>[^|]*?)\s*\|$"
)


def render(computed: float, decimals: int | None = None) -> str:
    """How precisely to quote a value, given the value and any precision its claim declares.

    Counts are counts.  Everything else gets four decimals, or six where four would round a real
    quantity to nothing -- a bound of 0.0002 printed as ``0.0000`` is a worse claim than a long one.

    The six-decimal rung has a floor of its own, and a study eventually reached it: paired
    agreement at solver precision put ``4.45e-08`` and ``4.72e-09`` in a table that printed both
    as ``0.000000``, which a literal zero also satisfies.  A figure that small is quoted in
    scientific notation instead, so the cell carries the magnitude rather than the absence of
    one.  ``claims.matches`` reads those to *significant* digits, which is the precision they
    were actually printed to.

    Every rung above reads one value alone, which is the one thing this function can see.  A
    claim of *agreement between two rows* is invisible here: an exact efficiency bound of
    ``0.13204392`` and the standard error ``0.13204485`` measured against it both print as
    ``0.1320``, and a reader cannot tell agreement to seven digits from a coincidence at four.
    ``decimals`` is where the study says how much precision that claim needs, through
    :attr:`~tests.studies.evidence.registry.StudyRecord.quoted_decimals`.  It widens the
    fixed-point rungs and never narrows them, so a declaration cannot quote a value to less
    precision than the value alone already earned.  A figure below the scientific-notation
    floor stays in scientific notation, because decimal places cannot carry it at all.

    Parameters
    ----------
    computed : float
        The value to quote, as its artefacts produce it.
    decimals : int or None, optional
        The decimal places the claim on this value needs, or ``None`` for the value alone.

    Returns
    -------
    str
        The value, as a published table cell prints it.
    """
    if decimals is None and computed == int(computed):
        return str(int(computed))
    if abs(computed) < 1e-6:
        return f"{computed:.3e}"
    places = 6 if abs(computed) < 0.001 else 4
    return f"{computed:.{places if decimals is None else max(places, decimals)}f}"


def _verdict(passed: object) -> str:
    """How a committed ``passed`` column reads in a published table."""
    return "pass" if bool(passed) else "**fail**"


ACCEPTED_LABEL = "accepted (named exception)"


def _accepted_by_exception(slug: str, implementation: str, scenario: str, estimand: str) -> bool:
    """Whether a truth row was accepted as valid by a named exception.

    An exception whose row also has an owner only lifts the ``reporting`` requirement, so that
    row still prints as failed.
    """
    # Imported here because ``red_cells`` itself imports this module.
    from tests.studies.evidence.red_cells import ACCEPTED_BY_EXCEPTION, OWNERS, RedKey

    key = RedKey(slug, "truth", f"{implementation}/{scenario}/{estimand}")
    return key in ACCEPTED_BY_EXCEPTION and key not in OWNERS


def _comparison_result(row: Any) -> str:
    """Render the paired conclusion instead of hiding it behind a Boolean.

    Three renderings for three states, because bold means "a claim this study made came out
    false" everywhere else in the document.  A passed cell is plain, a failed one is bold, and
    an ``"underpowered"`` cell is italic: it made no claim, so bolding it would report a
    design limit as a scientific result.
    """
    conclusion = str(getattr(row, "comparison_conclusion", "equivalent"))
    # A descriptive paired row carries no ``passed`` column and states no verdict.
    if conclusion == DESCRIPTIVE_CONCLUSION or bool(row.passed):
        return conclusion
    if conclusion == "underpowered":
        return f"*{conclusion}*"
    return f"**{conclusion}**"


def _resolution(row: Any) -> str:
    """The calibration leg's smallest supportable margin, against the declared one.

    ``n/a`` where the study declared the estimand's standard errors incomparable, because
    there is no calibration leg to resolve there and a number would imply one.
    """
    resolution = float(getattr(row, "calibration_excess_resolution", float("nan")))
    if not math.isfinite(resolution):
        return "n/a"
    margin = float(row.calibration_noninferiority_margin)
    marker = "" if bool(getattr(row, "calibration_resolved", True)) else " **>**"
    return f"{render(resolution)} vs {render(margin)}{marker}"


def _interval(lower: float, upper: float) -> str:
    return f"{render(float(lower))} to {render(float(upper))}"


def _table(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    return [header, rule, *("| " + " | ".join(row) + " |" for row in rows)]


def _accuracy_verdict(record: StudyRecord, row: Any) -> str:
    """The result cell of a truth row: a failed row the owner accepted says so instead of ``fail``."""
    if not bool(row.passed) and _accepted_by_exception(
        record.slug, str(row.implementation), str(row.scenario), str(row.estimand)
    ):
        return ACCEPTED_LABEL
    return _verdict(row.passed)


def _target_context(
    estimand: str, truth: float, margin: float, scale: str, *, paired: bool = False
) -> str:
    """Express the tolerance on the scale used by its decision."""
    ratio = estimand.split("[")[0] in {"rr", "or", "rr_regimen", "or_regimen"}
    unit = "ratio units" if ratio else "probability units"
    if paired:
        return f"Target {truth:+.6f}. Paired tolerance ±{margin:.6f} {unit}."
    target = truth_on_inference_scale(estimand, truth, scale)
    if scale != "identity":
        unit = f"{scale} {unit}"
    note = ""
    if ratio or estimand.startswith("ate_regimen["):
        null = truth_on_inference_scale(estimand, float(ratio), scale)
        if abs(target - null) <= margin:
            note = " The bias tolerance includes the null."
    return f"Target {target:+.6f}. Bias tolerance ±{margin:.6f} {unit}.{note}"


def _tested(
    record: StudyRecord, data: dict[str, pd.DataFrame], row: Any, *, paired: bool = False
) -> str:
    tested = descriptions.estimand(
        str(row.estimand), outcome_kind=record.outcome_kind, slug=record.slug
    )
    if record.slug != "point-treatment-survival":
        return tested
    # The red-cell ledger passes only the verdict tables.
    summary = data["summary"] if "summary" in data else pd.read_csv(record.artifact("summary.csv"))
    truth = summary.loc[
        (summary.scenario == row.scenario)
        & (summary.estimand == row.estimand)
        & (summary.implementation == (row.subject if paired else row.implementation)),
        "truth",
    ].item()
    context = _target_context(
        row.estimand,
        truth,
        row.mean_margin if paired else row.bias_margin,
        "identity" if paired else row.inference_scale,
        paired=paired,
    )
    if paired:
        context += f" Monte Carlo interval {_interval(row.paired_ci_lower, row.paired_ci_upper)}."
    return f"{tested}. {context}"


def _withheld_count(row: Any) -> str:
    count = getattr(row, "withheld_replicates", None)
    if count is None or pd.isna(count):
        return ""
    return f" ({int(count)} of {int(row.replicates)} withheld)"


_RULE_STUDIES = {"learned-rule-fold-covariance", "learned-rule-optimal-regret"}


def _delivery(row: Any, shown: dict[str, float], lost: int) -> str:
    """Both denominators, including on rows that pass."""

    def number(x: float) -> str:
        return render(float(x)) if math.isfinite(x) else "undefined"

    m = int(row.replicates)
    s = int(shown["shown_replicates"])
    h = round(row.coverage * m)
    w = int(shown["withheld_count"])
    issued = f"{h}/{s} = {number(shown['shown_coverage'])}"
    if s:
        issued += " (" + _interval(shown["shown_ci_lower"], shown["shown_ci_upper"]) + ")"
    text = (
        f"withheld {w}/{m}, lost {lost}, delivered {h}/{m} = {number(row.coverage)} "
        f"({_interval(row.coverage_ci_lower, row.coverage_ci_upper)}), shown {issued}, "
        f"SE ratio all {number(row.se_ratio)}, shown {number(shown['shown_se_ratio'])}"
    )
    if lost:
        n = m + lost
        iv = clopper_pearson(
            h,
            n,
            confidence_level=row.confidence_level if hasattr(row, "confidence_level") else 0.99,
        )
        text += f", per request {h}/{n} = {number(h / n)} ({_interval(iv.low, iv.high)})"
    return text


def _primary_delivery(record: StudyRecord, data: dict[str, pd.DataFrame], row: Any) -> str:
    if record.slug not in _RULE_STUDIES or "withheld" not in data.get("harness", {}):
        return render(float(row.coverage)) + _withheld_count(row)
    from tests.studies._learned_rule_fold_covariance_law import shown_statistics

    keys = ["scenario", "replicate", "estimand"]
    joined = data["replicates"].merge(
        data["harness"][[*keys, "withheld"]], on=keys, how="left", validate="1:1"
    )
    group = joined.loc[(joined.scenario == row.scenario) & (joined.estimand == row.estimand)]
    if len(group) != row.replicates or not group.withheld.isin([0, 1]).all():
        raise ValueError("incomplete primary delivery harness")
    lost = record.replicates_of(row.implementation, row.scenario) - len(group)
    return _delivery(row, shown_statistics(group, record), lost)


def accuracy_table(record: StudyRecord, data: dict[str, pd.DataFrame]) -> list[str]:
    """One row per implementation-estimand test against the law's known truth."""
    frame = data["performance"].sort_values(["scenario", "estimand", "implementation"])
    rows = [
        (
            descriptions.scenario(str(row.scenario), slug=record.slug),
            f"`{row.estimand}`",
            _tested(record, data, row),
            descriptions.implementation(str(row.implementation)),
            _interval(row.bias_ci_lower, row.bias_ci_upper),
            _primary_delivery(record, data, row),
            render(float(row.se_ratio)),
            _accuracy_verdict(record, row),
        )
        for row in frame.itertuples()
    ]
    return _table(ACCURACY_COLUMNS, rows)


def agreement_table(record: StudyRecord, data: dict[str, pd.DataFrame]) -> list[str]:
    """One row per paired comparison with the canonical implementation, led by a line that names it."""
    frame = data["equivalence"].sort_values(["scenario", "estimand"])
    rows = [
        (
            descriptions.scenario(str(row.scenario), slug=record.slug),
            f"`{row.estimand}`",
            _tested(record, data, row, paired=True),
            render(float(row.mean_difference)),
            render(float(row.margin_utilization)),
            render(float(row.rmse_ratio_upper)),
            render(float(row.coverage_difference)),
            str(record.comparison_kind(str(row.scenario), str(row.estimand))),
            _resolution(row),
            _comparison_result(row),
        )
        for row in frame.itertuples()
    ]
    lead = (
        f"Comparator-backed: a paired comparison with `{record.reference}` on the same samples. "
        "Each row reports estimate equivalence within the declared margin, the RMSE ratio "
        "and the coverage difference, and names its comparison kind."
    )
    return [lead, "", *_table(AGREEMENT_COLUMNS, rows)]


#: X132's studies, ``inverse-weight-calibration`` (Part A), its longitudinal study (Part B) and
#: its families study (Part C), and the families their gates read: each writes ``gates.csv`` in
#: the same form.
_IWC_SLUGS = frozenset(
    {
        "inverse-weight-calibration",
        "inverse-weight-calibration-longitudinal",
        "inverse-weight-calibration-families",
    }
)
_IWC_FAMILIES = frozenset({"inverse_weight", "balance"})


@functools.cache
def _iwc_gates(path: str) -> pd.DataFrame:
    return pd.read_csv(path).set_index("cell")


def _iwc_measured(row: Any, record: StudyRecord) -> str:
    """The count and the bound the gate reads, from the study's ``gates.csv``.

    A ceiling prints the one-sided 99% Clopper-Pearson upper bound, a floor the lower bound, B1
    its 99% percentile bootstrap interval, and a reading (no verdict) the two-sided 99%
    interval of ``properties.csv``.
    """
    assert str(row.property) in _IWC_FAMILIES, row.property
    gates = _iwc_gates(str(record.artifact("gates.csv")))
    gate = gates.loc[str(row.cell)]
    if gate["rule"] == "ratio":
        return (
            f"SE ratio {render(float(gate['rate']))}, 99% bootstrap interval "
            f"{_interval(gate['low'], gate['high'])}"
        )
    count, replicates = int(gate["rejections"]), int(gate["replicates"])
    head = f"{count:,} of {replicates:,}, rate {render(float(gate['rate']))}"
    if gate["rule"] == "ceiling":
        return f"{head}, 99% upper bound {render(float(gate['high']))}"
    if gate["rule"] in {"floor", "above"}:
        return f"{head}, 99% lower bound {render(float(gate['low']))}"
    return (
        f"{head}, two-sided 99% interval "
        f"{_interval(row.rejection_ci_lower, row.rejection_ci_upper)}"
    )


def property_table(record: StudyRecord, data: dict[str, pd.DataFrame]) -> list[str]:
    """One row per property cell, with the endpoint its own verdict was read from.

    The measured column is deliberately the endpoint the cell is judged on rather than a fixed
    column: a bias-gated cell is judged on its bias interval and a calibration cell on its SE
    ratio, and printing the same column for both would show a number that decided nothing.
    """
    if record.record_kind == "moments":
        return _moment_key_table(record)
    frame = data["properties"].sort_values(["property", "cell"])
    rows = []
    for row in frame.itertuples():
        tested, required = descriptions.cell(
            str(row.property),
            str(row.cell),
            exact_efficiency=_has_exact_efficiency(row),
            role=str(row.role),
            nuisance_count=record.nuisance_count,
            slug=record.slug,
            response_nuisance=(
                "response_correct" in record.property_cells.get(str(row.property), ())
            ),
        )
        rows.append(
            (
                f"`{row.property}`",
                f"`{row.cell}`",
                str(row.role),
                tested,
                required,
                (
                    _iwc_measured(row, record)
                    if record.slug in _IWC_SLUGS
                    else measured(row)
                    + _ladder_sides(row, data)
                    + (
                        ", " + _delivery(row, row._asdict(), int(row.failed_replicates))
                        if record.slug in _RULE_STUDIES and hasattr(row, "withheld_count")
                        else _withheld_count(row)
                        if row.property != "shared_target"
                        else ""
                    )
                ),
                _property_verdict(row),
            )
        )
    return _table(PROPERTY_COLUMNS, rows)


def _moment_key_table(record: StudyRecord) -> list[str]:
    """A moments record's property table (``record_kind="moments"``, X54 (l) plan 5.7): one row
    per floor key of its committed ``point-floors.csv``, not one per cell. Such a study reads
    tens of thousands of cells; its ``properties.csv`` holds every one. An ``LTMLE`` study's keys
    also name a panel design, and its sequential run leaves cells below a red undecided, which the
    row counts. Its reds are rows of ``properties.csv``, two to a cell: the interval and its IID
    control."""
    table = pd.read_csv(record.artifact("point-floors.csv"), keep_default_na=False)
    designs = "design" in table.columns
    rows = []
    for row in table.itertuples():
        shipped = f", shipped {int(float(row.shipped))}" if str(row.shipped) else ""
        reds = int(row.reds)
        if designs:
            open_cells = int(row.not_decided)
            rows.append(
                (
                    "`few_cluster_reference`",
                    f"`{row.family}/{row.design}/{row.kind}`",
                    "key",
                    f"every `{row.kind}` cell of the `{row.package_family}` fits on `{row.design}`",
                    "every cell from the floor up passes, or is a control its law cannot power",
                    f"floor {int(row.floor)} ({row.route}{shipped}); "
                    + (f"{reds} red row{'s' if reds > 1 else ''}" if reds else "no red row")
                    + (
                        f", {open_cells} cell{'s' if open_cells > 1 else ''} not decided"
                        if open_cells
                        else ""
                    ),
                    "reported" if int(row.unowned) == 0 else "**unowned red**",
                )
            )
            continue
        rows.append(
            (
                "`few_cluster_reference`",
                f"`{row.family}/{row.kind}`",
                "key",
                f"every `{row.kind}` cell of the `{row.package_family}` fits on the family's "
                "ladder: the shipped interval and its IID control",
                "the key's floor: the smallest count from which every cell at or above it "
                "passes G1, G2 and both control clauses",
                f"floor {int(row.floor)} ({row.route}{shipped}); "
                + (
                    f"{reds} red cells, each below the floor or an unpowered control"
                    if reds
                    else "no red cell"
                ),
                "reported" if int(row.unowned) == 0 else "**unowned red**",
            )
        )
    return _table(PROPERTY_COLUMNS, rows)


def _ladder_sides(row: Any, data: Any) -> str:
    """A dose ladder rung's rejections split by the side of ``rho``, counted from the row file.

    The separation rules of ``learner-assessment-dose`` read the rejections with ``rho > 1``
    only, so the measured column prints the split beside the two-sided rate (review B3, N5).
    """
    cell = str(row.cell)
    if str(row.property) != "dose_ladder" or not cell.endswith(("__top", "__small")):
        return ""
    rows = data["property_replicates"]
    rows = rows.loc[(rows["property"] == "dose_ladder") & (rows["cell"] == cell)]
    rejected = rows["rejected"].astype(bool)
    up = int((rejected & (rows["estimate"] > 1.0)).sum())
    down = int((rejected & (rows["estimate"] < 1.0)).sum())
    return f"; {up} rejections with rho > 1 and {down} with rho < 1 of {len(rows)}"


def _property_verdict(row: Any) -> str:
    """How a property row's result reads, which its role decides.

    A reported family states no verdict, so "pass" would be the wrong word: it is the word
    every gated row beside it uses to mean "a declared margin was met", and a reader cannot
    tell the two apart once they are spelled the same. See
    :data:`~tests.studies.evidence.property_verdicts.DIAGNOSTIC_ROLE`.
    """
    if str(row.role) == property_verdicts.DIAGNOSTIC_ROLE:
        return "reported"
    return _verdict(row.passed)


def _reads_score(row: Any) -> bool:
    """Whether a ``correction_necessity`` cell is one of the closed-score and initial-score pair."""
    return str(row.cell).endswith(("__closed_score", "__initial_score_control"))


#: The share and reported families of ``isotonic-binding`` (X76 (g)).  X33's ``binding_witness``
#: shares the family name and publishes ``exceeds_share``, which these rows do not.
_ISOTONIC_FAMILIES = frozenset(
    {"binding_witness", "material_move", "reported_levels", "reported_large_move"}
)
#: The cells of those families whose row is a share with a placeholder SE.
_ISOTONIC_SHARE_PREFIXES = (
    "never_t1",
    "binding_t1",
    "always_binding_t1",
    "se_present",
    "always_se",
)


#: The families of ``ovb-limit-default-level`` and ``ovb-limit-plain``: one limit read at four
#: levels, and in the second study the limit of the rule before X326.
_LEVEL_FAMILIES = frozenset(
    {
        "default_level_coverage",
        "upper_level_coverage",
        "level_control",
        "wide_level_control",
        "moved_logit_control",
    }
)


def _level_measured(row: Any) -> str:
    """The one-sided coverage of a limit, with the share and coverage of the draws in scope.

    The default family alone publishes the refusal rate and the in-scope share. The interval of
    the in-scope coverage is the exact 99% interval over the draws of that share.
    """
    measured = f"one-sided coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
    share = getattr(row, "in_scope_share", None)
    if share is None or pd.isna(share):
        return measured
    draws = round(float(share) * float(row.in_scope_share_draws))
    covered = round(float(row.in_scope_coverage) * draws)
    inside = clopper_pearson(covered, draws, confidence_level=0.99)
    return (
        f"{measured}, in scope on {render(float(share))} of draws and "
        f"{_interval(inside.low, inside.high)} there, refused {render(float(row.refusal_rate))}"
    )


def _isotonic_measured(row: Any) -> str:
    """An ``isotonic-binding`` row: a share, a stalled-fit count, or a level's interval.

    A share row's SE is a placeholder of one, so its bias, SE ratio and rejection columns
    mean nothing and are never printed (``isotonic_binding_properties.SHARE_COLUMNS``).
    """
    cell = str(row.cell)
    if cell == "stalled_fits":
        return f"{int(row.stalled_fits)} logistic fits stopped at max_iter"
    if cell.startswith(_ISOTONIC_SHARE_PREFIXES):
        return f"share {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
    measured = (
        f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
        f"coverage {render(float(row.coverage))}, SE ratio {render(float(row.se_ratio))}"
    )
    if pd.notna(getattr(row, "coverage_with_se", None)):
        measured += f", coverage on draws with an SE {render(float(row.coverage_with_se))}"
    if pd.notna(getattr(row, "disagree_share", None)):
        measured += (
            f", intervals disagree on {render(float(row.disagree_share))}, coverage difference "
            f"{_interval(row.coverage_difference_ci_lower, row.coverage_difference_ci_upper)}, "
            f"largest move {render(float(row.max_move))} SE"
        )
    return measured


#: What each gate of ``outcome-floor-targeting`` reads, as its row prints it.
_OUTCOME_FLOOR_GATES = {
    "se_ratio": "mean-SE ratio",
    "policy_se_ratio": "mean-SE ratio",
    "policy_ratio_control": "mean-SE ratio",
    "coverage": "coverage",
    "policy_coverage": "coverage",
    "policy_coverage_control": "coverage",
    "policy_wald_control": "coverage",
    "bias": "standardized bias",
    "bias_control": "standardized bias",
    "policy_bias": "standardized bias",
    "runaway": "runaway rate",
    "converged_runaway": "converged runaway rate",
    "converged_share": "converged share minus that at the fixed floor",
    "mean_difference": "mean difference from the fixed floor, in SDs",
    "start_control": "mean difference from the fixed floor, in SDs",
    "bias_difference": "mean difference from the fixed floor, in SDs",
    "spread": "SD ratio to the fixed floor",
    "spread_control": "SD ratio to the fixed floor",
}


@functools.cache
def _outcome_floor_gates() -> dict[str, str]:
    """The interval of each gate of ``outcome-floor-targeting``, by property cell."""
    from tests.studies.outcome_floor_targeting import STUDY

    out: dict[str, list[str]] = {}
    for gate in pd.read_csv(STUDY.artifact("gates.csv")).itertuples(index=False):
        # ``policy_nominal`` reads the interval that ``policy_coverage`` prints.
        if gate.gate != "policy_nominal":
            words = f"{_OUTCOME_FLOOR_GATES[gate.gate]} {_interval(gate.ci_lower, gate.ci_upper)}"
            out.setdefault(str(gate.cell), []).append(words)
    return {cell: ", ".join(parts) for cell, parts in out.items()}


@functools.cache
def _thin_node_gates() -> dict[str, str]:
    """What each gate of ``thin-node-supplement`` read, by property cell."""
    from tests.studies.canonical_thin_node_supplement import GATES_ARTIFACT, STUDY, cell_name

    words = {
        "coverage": "coverage {observed} on {draws} flagged samples, lower end {value}",
        "control": "coverage {observed} on {draws} flagged samples, upper end {value}",
        "width": "SE ratio over the shown samples {observed}, upper end {value}",
        "gain": "coverage {observed} below the shipped interval on the same samples",
        "status": "{observed} statuses moved in {draws} readings",
    }
    out: dict[str, list[str]] = {}
    for gate in pd.read_csv(STUDY.artifact(GATES_ARTIFACT)).itertuples(index=False):
        text = words[gate.gate].format(
            observed=int(gate.observed) if gate.gate == "status" else render(gate.observed),
            value=render(gate.value),
            draws=f"{int(gate.draws):,}",
        )
        out.setdefault(cell_name(gate.cell, gate.horizon, gate.arm), []).append(text)
    return {cell: "; ".join(parts) for cell, parts in out.items()}


def measured(row: Any) -> str:
    """The endpoint a cell's own verdict was read from, named and valued.

    Public because two tables print it: a study's property table and the red-cell ledger in
    :mod:`tests.studies.evidence.red_cells`.  One function keeps the two from describing the
    same failed cell by different numbers.

    Parameters
    ----------
    row : Any
        One ``properties.csv`` row, as ``itertuples`` yields it.

    Returns
    -------
    str
        The endpoint, named and rendered as a published table cell prints it.
    """
    if getattr(row, "property", None) == "contrast_interval":
        return ", ".join(
            f"{name.replace('_', ' ')} {getattr(row, name):.4f}"
            for name in (
                "floor",
                "ceiling",
                "below",
                "above",
                "none",
                "mover",
                "length",
                "wald_above",
                "reverse_above",
                "plain",
            )
            if pd.notna(getattr(row, name))
        )
    if hasattr(row, "shown_fallbacks"):
        # ``learned-regimen-fold-covariance`` (X335): coverage and SE ratio of the shown intervals,
        # and the attempts that show none. Its ``calibration`` shares a name with ``ep-assessment``.
        missing = int(row.withheld) + int(row.refused)
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}, "
            f"{missing:,} of {int(row.attempts):,} attempts without an interval"
        )
    family = str(row.property)
    if family == "thin_node_supplement":
        # A gated row prints what its gates read, a reported one the reading of all its samples.
        gates = _thin_node_gates().get(str(row.cell))
        return gates or (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"mean-SE ratio {render(float(row.se_ratio))}"
        )
    riesz = _riesz_measured(row, family)
    if riesz is not None:
        return riesz
    # ``correction_necessity`` names two kinds of cell.  The DR-TMLE kind reads a score, and the
    # kind with a corrected and an uncorrected arm reads the bias of the pair.
    if family in _BIAS_GATED or (family == "correction_necessity" and not _reads_score(row)):
        measured = (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"margin {render(float(row.bias_margin))}"
        )
        # The selector families carry a second endpoint their *joint* verdict is read from,
        # and a bias interval alone cannot show it.  A path that quietly chose the control's
        # own mechanism reaches a ratio of one while its bias row looks like any other red
        # cell, so the number that separates the two belongs in the column a reader reads.
        if family == "selector_necessity" and pd.notna(getattr(row, "rmse_ratio", None)):
            measured += f", RMSE ratio {render(float(row.rmse_ratio))}"
            # A record that gates the ratio's bootstrap bound prints the bound it gates.
            if pd.notna(getattr(row, "rmse_ratio_upper", None)):
                measured += f", 99% upper {render(float(row.rmse_ratio_upper))}"
        # The randomizer projection's joint clause reads the spread ratio of its two arms.
        if family == "randomizer_projection" and pd.notna(
            getattr(row, "projection_sd_ratio", None)
        ):
            measured += (
                f", sd ratio {render(float(row.projection_sd_ratio))}, 99% upper "
                f"{render(float(row.projection_sd_ratio_ci_upper))}"
            )
        # The union-model family carries a second endpoint for the same reason.  A collapsed
        # nuisance reports an error two orders of magnitude off its own spread and leaves the
        # bias interval looking like any other cell's, so the ratio the screen is read from
        # belongs in the column a reader reads.
        if family in property_verdicts.UNION_MODEL_FAMILIES:
            measured += f", SE ratio {render(float(row.se_ratio))}"
        if (
            family in {"weight_necessity", "learner_weight_necessity"}
            and str(row.role) == "control"
        ):
            measured += (
                ", selected-target bias "
                f"{_interval(row.alternative_bias_ci_lower, row.alternative_bias_ci_upper)}, "
                f"margin {render(float(row.alternative_bias_margin))}"
            )
        elif str(row.role) == "control" and pd.notna(getattr(row, "alternative_truth", None)):
            # A control that also answers to an exact limit: its own bias interval says it
            # misses the truth, and this one says it reaches the limit it claims.
            measured += (
                ", bias around its limit "
                f"{_interval(row.alternative_bias_ci_lower, row.alternative_bias_ci_upper)}, "
                f"margin {render(float(row.alternative_bias_margin))}"
            )
        return measured
    if family in _TAIL_FAMILIES and pd.notna(getattr(row, "below_count", None)):
        # ``asymmetric-wald``: the legs read the first 2,000 fits and the tail clause all of
        # them, so the row prints the lower leg, the shown fits' upper end and both tails.
        tails = (
            f"tails {int(row.below_count)} below and {int(row.above_count)} above, 99% lower "
            f"ends {render(float(row.below_ci_lower))} and {render(float(row.above_ci_lower))}"
        )
        if family == "witness":
            return tails
        measured = (
            f"lower leg {_interval(row.lower_leg_ci_lower, row.lower_leg_ci_upper)}, shown "
            f"upper end {render(float(row.leg_shown_ci_upper))}, {tails}"
        )
        if family == "owner_coverage":
            measured += (
                f", paired gain {int(row.gain_b)} against {int(row.gain_c)}, "
                f"lower bound {render(float(row.gain_lower))}"
            )
        return measured
    if family in _TWO_LEG_FAMILIES:
        # ``small-sample-wald``: a coverage cell is judged on two legs that read different
        # denominators, the lower leg over every requested fit and the upper leg over the
        # shown ones, so the row prints both rather than one coverage interval.
        measured = (
            f"lower leg {_interval(row.lower_leg_ci_lower, row.lower_leg_ci_upper)}, "
            f"shown {_interval(row.shown_ci_lower, row.shown_ci_upper)}"
        )
        if str(row.cell) in _PAIRED_GAIN_CELLS:
            measured += (
                f", paired gain {int(row.gain_b)} against {int(row.gain_c)}, "
                f"lower bound {render(float(row.gain_lower))}"
            )
        return measured
    if family == "boundary_node":
        # ``boundary-node-ltmle``: a supplemented row is judged on its bias and, where gated,
        # its firing coverage or all-draw coverage; the control on its two paired clauses on
        # the firing draws; a reported arm prints its all-draw and firing coverage.
        firing = (
            f"firing coverage {_interval(row.firing_ci_lower, row.firing_ci_upper)} "
            f"on {int(row.firing_draws)} draws"
        )
        if row.role == "control":
            return (
                f"{firing}; gained {int(row.mcnemar_gained)}, lost {int(row.mcnemar_lost)}, "
                f"McNemar lower {render(float(row.mcnemar_lower))}; oracle gained "
                f"{int(row.oracle_gained)}, lost {int(row.oracle_lost)}, lower "
                f"{render(float(row.oracle_gain_lower))}"
            )
        coverage = f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
        if row.role == "positive":
            return (
                f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, margin "
                f"{render(float(row.bias_margin))}; {coverage}; {firing}"
            )
        return f"{coverage}; {firing}"
    if family in _POLICY_VARIANCE_FAMILIES:
        # ``mtp-policy-variance``: an option row is judged on its coverage floor and its SE-ratio
        # clause, a control on one of the two, and a reported row reads both, so every row
        # prints both intervals with the code-read reading and the lowest-SE-quartile coverage.
        measured = (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        )
        if pd.notna(getattr(row, "q1_coverage", None)):
            measured += (
                f", lowest-SE-quartile coverage {render(float(row.q1_coverage))} "
                f"({_interval(row.q1_coverage_ci_lower, row.q1_coverage_ci_upper)})"
            )
        if pd.notna(getattr(row, "rms_ratio", None)):
            measured += f", RMS ratio {_interval(row.rms_ratio_ci_lower, row.rms_ratio_ci_upper)}"
        reading = getattr(row, "reading", None)
        if isinstance(reading, str) and reading:
            measured += f", reads {reading}"
        return measured
    if family in {"non_h1", "witness"}:
        return f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
    if family in {"label_supported", "inside_limit", "names_width", "early_horizon"}:
        # The two studies of in-sample width: the row's ``covered`` column holds an event of the label.
        return f"share {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
    if family in {"arm_means", "levels"}:
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family in {"narrow_past_limit", "penalty_contrast", "twin_ratio"}:
        # The same studies: a control or a reading of the interval's width.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        )
    if family in {"exact_endpoint_coverage", "fold_norm_gap"}:
        # ``learned-rule-ovb-limits`` (X11 (n2)): the reported limit's one-sided coverage of the
        # row's target, reported with no verdict; the gap rows add the fold-norm gap.
        measured = f"one-sided coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
        if family == "fold_norm_gap":
            measured += f", gap {render(float(row.mean_fold_norm_gap))}"
        return measured
    if family in _LEVEL_FAMILIES:
        return _level_measured(row)
    if family in {"root_n_rate", "instrument_slow_outcome_rate"}:
        return f"slope {_interval(row.slope_ci_lower, row.slope_ci_upper)}"
    if family in _ISOTONIC_FAMILIES and pd.isna(getattr(row, "exceeds_share", None)):
        return _isotonic_measured(row)
    if family in {"residual_witness", "patience_witness", "late_confounder_stop", "reported_stop"}:
        # X76 (a) and (c): a share of draws (a residual that reaches 0.01 SE, a counter that
        # stopped, a model without W1), with its exact interval.
        measured = f"share {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
        if family == "late_confounder_stop" and pd.notna(
            getattr(row, "conditional_bias_over_sd", None)
        ):
            measured += (
                f", bias on those draws {render(float(row.conditional_bias_over_sd))} whole-path SD"
            )
        return measured
    if family in {"greedy_late_confounder", "reported_displacement"}:
        # X76 (c): the mean paired difference against the whole path on the same draws, in
        # whole-path SDs, and the share of draws on which the two estimates are identical.
        return (
            f"mean difference {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"{render(float(row.paired_over_whole_sd))} whole-path SD, identical on "
            f"{render(float(row.identical_share))}"
        )
    if family in {"residual_necessity", *_RULE_REPORTED}:
        # X76 (a): a coverage reading of the plain or widened interval, with the residual the
        # rule left beside it.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}, "
            f"mean absolute residual {render(float(row.mean_abs_residual))} SE"
        )
    if family in _X76_REPORTED:
        # The reported fits of the X76 option studies: no verdict, so the row prints the
        # bias, the coverage and the SE ratio beside the exact-law limit where the law fixes
        # one.  A trimmed share (``trimmed_share``, or ``share_<fit>_node<k>`` per node) is a
        # proportion with a placeholder SE, so it prints its mean.
        if str(row.cell) == "trimmed_share" or str(row.cell).startswith("share_"):
            return (
                f"mean share {render(float(row.mean_estimate))} against {render(float(row.truth))}"
            )
        measured = (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {render(float(row.coverage))}, SE ratio {render(float(row.se_ratio))}"
        )
        for column, label in (
            ("exact_bias_over_sd", "exact bias"),
            ("exact_se_ratio", "exact SE ratio"),
            ("exact_bias", "exact bias"),
        ):
            limit = getattr(row, column, None)
            if limit is not None and pd.notna(limit):
                unit = " SD" if column == "exact_bias_over_sd" else ""
                measured += f", {label} {render(float(limit))}{unit}"
        return measured
    if family == "misspecification_control":
        # The control fails on its bias and its coverage while the standard error stays right,
        # so the row prints all three: the failure is the estimate's, not the interval's width.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"margin {render(float(row.bias_margin))}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family == "target_bias":
        # X239: the bias of the calibration cells, whose SE ratio the calibration family reads.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"margin {render(float(row.bias_margin))}"
        )
    if family in {"adaptive_learners", "positivity_reporting", "common_error"}:
        # Reported with no verdict: the bias interval and the coverage of a plug-in diagnostic,
        # or of a common error added to two arm means (X239).
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family == "double_robust_contraction":
        # Two shapes in one family, and the split is the verdict's rather than the table's: a
        # fitted rate answers to its slope and a ladder rung to its coverage.  Printing the
        # bias for a rung would show the number ``double_robustness`` is judged on beside a
        # verdict that was not read from it.
        if str(row.cell).startswith("rate_"):
            return f"slope {_interval(row.slope_ci_lower, row.slope_ci_upper)}"
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"bias {render(float(row.bias))}"
        )
    if family == "stratified_contraction":
        # Fix-6's stratified ladder: a rate row answers to its slope, and a rung to its SE ratio
        # alone, so the rung prints that interval beside its published bias and coverage, and
        # the coverage its bias and SE ratio imply.
        if "__rate_" in str(row.cell):
            return f"slope {_interval(row.slope_ci_lower, row.slope_ci_upper)}"
        rung = (
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}, "
            f"bias {render(float(row.standardized_bias))} SD, "
            f"coverage {render(float(row.coverage))}"
        )
        if str(row.role) == "control":
            return rung
        return f"{rung} against {render(float(row.implied_coverage))} implied"
    if family in {"refuter_size", "refuter_power"}:
        # The cell's verdict reads the count of its trials, so the row prints that count.
        word = "rejections" if family == "refuter_size" else "detections"
        count = round(float(row.rejection_rate) * int(row.replicates))
        return f"{word} {count} of {int(row.replicates)}"
    if family in {
        "censored_pit",
        "censored_pit_local",
        "path_calibration",
        "calibration_columns",
    }:
        # survival-calibration-continuous and -local, longitudinal-calibration (X131 Parts A to C)
        # and calibration-columns (X344): each verdict reads the Wilson interval of the cell's
        # rejection count, so the row prints the count and its rate.
        count = round(float(row.rejection_rate) * int(row.replicates))
        return (
            f"rejections {count} of {int(row.replicates)}, rate {render(float(row.rejection_rate))}"
        )
    if family in {"refuter_size_relative", "refuter_mutation"}:
        # refuter-sampled (X106 H): the cell's rejection count beside the 90% interval of its
        # rate minus the full cell's, which the relative and mutation verdicts read.
        count = round(float(row.rejection_rate) * int(row.replicates))
        return (
            f"rejections {count} of {int(row.replicates)}, difference "
            f"{_interval(row.relative_ci_lower, row.relative_ci_upper)}"
        )
    if family == "refuter_reported":
        # refuter-sampled (X106 H): a reported rate with its exact 99% interval, no verdict.
        return (
            f"rejection {render(float(row.rejection_rate))}, "
            f"{_interval(row.rejection_ci_lower, row.rejection_ci_upper)}"
        )
    if family in {"fwer_calibration", "family_wise_error"}:
        # variable-importance (X125): the family-wise error rate with its Clopper-Pearson
        # 99% interval, which the band, the ceiling or the control floor reads.
        return (
            f"FWER {render(float(row.rejection_rate))}, "
            f"{_interval(row.rejection_ci_lower, row.rejection_ci_upper)}"
        )
    if family == "false_discovery":
        # Reported: the false discovery rate (mean FDP) beside the reference q m0 / m, and the
        # share of draws with any false discovery.
        return (
            f"FDR {render(float(row.mean_estimate))} against q m0 / m "
            f"{render(float(row.truth))}, P(FDP > 0) {render(float(row.rejection_rate))}"
        )
    if family == "correlation_error":
        return f"mean Frobenius distance {render(float(row.mean_estimate))}"
    if family == "adjustment_witness":
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {render(float(row.coverage))}, SE ratio {render(float(row.se_ratio))}"
        )
    if family in {"type_i_error", "power", property_verdicts.WARNING_RATE_FAMILY}:
        return (
            f"rejection {render(float(row.rejection_rate))}, "
            f"{_interval(row.rejection_ci_lower, row.rejection_ci_upper)}"
        )
    if family == "isotonic_projection":
        # Reported, with no margin to read: the share of replications in which the projection
        # moved the level.
        return (
            f"binding share {render(float(row.rejection_rate))}, "
            f"{_interval(row.rejection_ci_lower, row.rejection_ci_upper)}"
        )
    if family == "root_n_and_efficiency":
        return (
            f"bias {render(float(row.bias))}, coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family == "ic_gap":
        # ``mtp-density-tails``: the influence-curve gap SD(IC - D0) / SD(D0) over a cell's
        # draws.  A 2,000 row is judged on its median, a 20,000 row on its largest gap and on
        # its median over the 2,000 median of the same arm.
        measured = (
            f"median gap {render(float(row.median_gap))}, largest gap {render(float(row.max_gap))}"
        )
        if pd.notna(getattr(row, "gap_fall", float("nan"))):
            measured += f", median over the 2,000 median {render(float(row.gap_fall))}"
        return measured
    if family == "cluster_warning":
        # ``mtp-density-tails``: the draws on which the isolated-cluster helper warns.
        return f"warned on {int(row.warned_draws)} of {int(row.replicates)} draws"
    if family == "interval_calibration":
        measured = (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        )
        if pd.notna(getattr(row, "remainder_proxy", float("nan"))):
            # The classifier DR rows of ``mtp-density-tails`` publish the mean remainder
            # proxy, in efficiency-bound standard errors.
            measured += f", mean remainder proxy {render(float(row.remainder_proxy))} SE"
        if _has_exact_efficiency(row):
            measured += (
                ", empirical efficiency ratio "
                f"{_interval(row.efficiency_empirical_ci_lower, row.efficiency_empirical_ci_upper)}, "
                "reported efficiency ratio "
                f"{_interval(row.efficiency_reported_ci_lower, row.efficiency_reported_ci_upper)}"
            )
        return measured
    if family == "generated_design":
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        )
    if family == "repeat_increment":
        # The median's SE ratio minus the first draw's, read against its ceiling.
        return (
            f"increment {render(float(row.increment))}, "
            f"{_interval(row.increment_ci_lower, row.increment_ci_upper)}, "
            f"ceiling {render(float(row.increment_ceiling))}"
        )
    if family == "ipsi_primary":
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"margin {render(float(row.bias_margin))}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        )
    if family == "single_draw_reading":
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        )
    if family == "split_displacement":
        return f"displacement share {render(float(row.displacement_share))}"
    if family == "simultaneous_coverage":
        # A joint cell has no scalar estimand, so its row carries only the coverage its verdict
        # is read from.  The bias and SE columns hold a max-t statistic and a critical value.
        measured = f"joint coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
        # A reference control also reports the paired gain of its t band over it, which gates
        # nothing (band-t-reference).
        if str(row.role) == "reference_control" and pd.notna(
            getattr(row, "coverage_gain_ci_lower", None)
        ):
            measured += (
                ", paired gain of the t band "
                f"{_interval(row.coverage_gain_ci_lower, row.coverage_gain_ci_upper)}"
            )
        return measured
    if family == property_verdicts.FOLD_POLICY_FAMILY:
        measured = f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
        # Absent on the reference arm, which is differenced against itself.
        if pd.notna(getattr(row, "coverage_gain_ci_lower", None)):
            measured += (
                ", paired coverage difference "
                f"{_interval(row.coverage_gain_ci_lower, row.coverage_gain_ci_upper)}"
            )
        return measured
    if family == "clustered_inference":
        if str(row.role) == property_verdicts.DIAGNOSTIC_ROLE:
            # A reported arm is paired with no control, so it has no coverage gain, and its
            # summary carries no SE-ratio interval: the arm reuses its positive's point and SE.
            se_ratio = (
                _interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)
                if pd.notna(row.se_ratio_ci_lower)
                else render(float(row.se_ratio))
            )
            return (
                f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
                f"SE ratio {se_ratio}"
            )
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}, "
            "paired coverage gain "
            f"{_interval(row.coverage_gain_ci_lower, row.coverage_gain_ci_upper)}"
        )
    if family == "estimand_weighting":
        return f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
    if family == "cluster_aggregation_rule":
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family == "few_cluster_candidate":
        # X54 part (c): the paired all-draw coverage gain of the candidate over the shipped
        # interval on the same draws, and the row's own all-draw coverage.
        return (
            f"all-draw coverage {render(float(row.coverage))}, paired coverage gain "
            f"{_interval(row.coverage_gain_ci_lower, row.coverage_gain_ci_upper)}"
        )
    if family == "few_cluster_candidate_pooled":
        return (
            "pooled paired coverage gain "
            f"{_interval(row.coverage_gain_ci_lower, row.coverage_gain_ci_upper)} over "
            f"{int(row.pooled_cells)} cells from {int(row.pooled_start)} clusters"
        )
    if family == "few_cluster_reference":
        if str(row.role) == "control" and pd.notna(getattr(row, "paired_se_ratio_ci_upper", None)):
            # The verdict reads the paired ratio and the positive arm's SE-ratio endpoint, not
            # the control's own IID SE over the empirical SD. A table summarised before the
            # two-clause rule has no paired columns and prints the row's own reading below.
            return (
                "paired IID/cluster SE ratio "
                f"{_interval(row.paired_se_ratio_ci_lower, row.paired_se_ratio_ci_upper)}, "
                "paired positive SE-ratio upper endpoint "
                f"{render(float(row.paired_positive_se_ratio_ci_upper))}"
            )
        if pd.isna(row.se_ratio_ci_lower) and getattr(row, "shown_draws", 1) == 0:
            # Wang et al.'s inflation is undefined while J <= p, so no draw shows its interval.
            return f"no draw of {int(row.replicates):,} shows an interval"
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        )
    if family in {"corrected_mar_inference", "ordinary_targeting"}:
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family == property_verdicts.ONE_WRONG_FAMILY:
        # Four rules in one family, and each row prints the endpoint its own rule reads.
        kind = property_verdicts.one_wrong_kind(str(row.cell))
        if kind == "growth":
            return f"growth {render(float(row.growth))}, {_interval(row.growth_ci_lower, row.growth_ci_upper)}"
        if kind == "first_order":
            return (
                f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
                f"margin {render(float(row.bias_margin))}, SE ratio {render(float(row.se_ratio))}"
            )
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}, "
            f"{_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        )
    if family == "one_wrong_reported":
        # Reported, with no margin to read: the bias, coverage and SE ratio of each arm.
        return (
            f"bias {render(float(row.standardized_bias))} SD, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family in {"known_mechanism_accuracy", "known_score_accuracy"}:
        # A positive cell answers to the bias margin, the coverage floor and the SE screen
        # together; the control to its bias alone, so the margin is printed beside it.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"margin {render(float(row.bias_margin))}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family in {"ice_necessity", "ice_reported", "shared_target", "extrapolation_report"}:
        # Accuracy of one fit on one plan.  The necessity pairs print the bias margin beside the
        # interval, because the NICE arm answers to it and the ICE control must exceed it.
        measured = f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}"
        if family == "ice_necessity":
            measured += f", margin {render(float(row.bias_margin))}"
        measured = (
            f"{measured}, coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
        withheld = getattr(row, "withheld_replicates", None)
        if family == "shared_target" and withheld is not None and pd.notna(withheld):
            # ``parametric-gformula``: an ``LTMLE`` cell pools the plug-in intervals of its
            # withheld replicates into the readings above, so it prints how many withheld and
            # the coverage of the shown replicates alone, as ``fold_variance_calibration`` does.
            measured += f"; {int(withheld)} of {int(row.replicates)} replicates withheld"
            if pd.notna(row.shown_coverage_ci_lower):
                measured += (
                    ", shown coverage "
                    f"{_interval(row.shown_coverage_ci_lower, row.shown_coverage_ci_upper)}"
                )
        return measured
    if family == "fold_variance_calibration":
        # ``few-cluster-fold-variance``: a positive or deflated row reads its shown coverage,
        # all-draw coverage and variance-ratio lower end (the positive rule); the IID control
        # its median paired IID/cluster SE ratio; a diagnostic arm the same three readings.
        if str(row.cell).endswith("__iid_t_control"):
            return (
                f"median paired IID/cluster SE ratio {render(float(row.paired_median_ratio))}, "
                f"{_interval(row.paired_median_ci_lower, row.paired_median_ci_upper)}"
            )
        return (
            f"shown coverage {_interval(row.shown_ci_lower, row.shown_ci_upper)}, "
            f"all-draw coverage {_interval(row.all_draw_ci_lower, row.all_draw_ci_upper)}, "
            f"variance ratio {render(float(row.variance_ratio))}, "
            f"{_interval(row.variance_ratio_ci_lower, row.variance_ratio_ci_upper)}"
        )
    if family == "bootstrap_coverage":
        return f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
    if family == "variance_direction":
        # Reported, with no margin to read.  Each row prints its own spread and SE ratio, and
        # the ratio of the two spreads, which both rows store, is printed once: on the
        # estimated-mechanism row, the numerator.
        measured = (
            f"empirical SD {render(float(row.empirical_se))}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
        if not str(row.cell).endswith("known_mechanism"):
            measured += (
                ", estimated-over-declared spread ratio "
                f"{render(float(row.sd_ratio_estimated_over_known))}, "
                f"{_interval(row.sd_ratio_ci_lower, row.sd_ratio_ci_upper)}"
            )
        return measured
    if family == "correction_necessity":
        return f"score {_interval(row.bias_ci_lower, row.bias_ci_upper)}"
    if family in {"repeat_stability", "efficiency_gain"}:
        # The positive rows read the upper endpoint below the boundary; the control reads it at
        # or above, so the control's text says the endpoint reaches the boundary.  The
        # known-score study's ``efficiency_gain`` reads the same paired spread ratio.
        # A diagnostic stability cell (``adaptive-iptw-repeats``) declares no boundary.
        reach = ", reached by the upper endpoint" if str(row.role) == "control" else ""
        measured = (
            f"spread ratio {render(float(row.spread_ratio))}, "
            f"{_interval(row.spread_ratio_ci_lower, row.spread_ratio_ci_upper)}"
        )
        boundary = getattr(row, "spread_ratio_boundary", None)
        if boundary is None or pd.isna(boundary):
            return measured
        return f"{measured}, boundary {render(float(boundary))}{reach}"
    if family == "in_sample_agreement":
        # A reported distance with no truth and no standard error of its own, so it has no
        # bias or SE-ratio interval to print.
        return (
            "mean absolute difference / SE "
            f"{render(float(row.mean_abs_difference_over_se))}, "
            "share of draws with the in-sample estimate inside the cross-fitted interval "
            f"{float(row.coverage):.4f}"
        )
    if family == "static_reduction":
        return f"maximum paired difference {render(float(row.maximum_static_difference))}"
    if family == "natural_course_identity":
        return f"maximum paired difference {render(float(row.maximum_identity_difference))}"
    if family in {"support_loss", "learned_mechanism"}:
        # X39's reported readings: the accuracy of one fit, and for a support-loss pair the
        # share of rows at a mechanism bound, node by node.  No margin reads either.
        measured = (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
        shares = [
            render(float(value))
            for value in (getattr(row, f"binding_share_{node}", None) for node in range(1, 6))
            if pd.notna(value)
        ]
        if family == "support_loss" and shares:
            measured += f", binding share by node {', '.join(shares)}"
        return measured
    if family == "sequential_double_robustness" and not hasattr(row, "absolute_bias_bound"):
        # X39's rows read the shared bias rule: a positive inside its margin, a control outside
        # it.  A reported row at n = 4,000 prints the same endpoints and states no verdict.
        measured = (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"margin {render(float(row.bias_margin))}"
        )
        if str(row.role) != "control":
            measured += (
                f", coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
                f"SE ratio {render(float(row.se_ratio))}"
            )
        return measured
    if family == "sequential_double_robustness":
        # Three rules in one family (``longitudinal_sdr_properties``), and each row prints the
        # endpoints its own rule reads.
        cell = str(row.cell)
        if str(row.role) == "control":
            return (
                f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
                f"empirical SD {render(float(row.empirical_se))}, "
                f"SE ratio {render(float(row.se_ratio))}"
            )
        if cell.startswith(("both_correct", "P_C")):
            return (
                f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
                f"margin {render(float(row.bias_margin))}, "
                f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
                f"SE ratio {render(float(row.se_ratio))}"
            )
        return (
            f"absolute bias + 2 MCSE {render(float(row.absolute_bias_bound))}, "
            f"SE ratio {render(float(row.se_ratio))}, coverage {float(row.coverage):.4f}"
        )
    if family == "construction_diagnostic":
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {float(row.coverage):.4f}, SE ratio {render(float(row.se_ratio))}"
        )
    if family == "sdr_tmle_agreement":
        return f"mean absolute difference / SE {render(float(row.mean_abs_difference_over_se))}"
    if family == "mechanism_targeting":
        # A positive cell answers to its bias and its SE-ratio interval, the outcome-only
        # control to a bias interval beyond the margin.
        measured = (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"margin {render(float(row.bias_margin))}"
        )
        if str(row.role) != "control":
            measured += f", SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        return measured
    if family in {"single_robustness", "censoring_complete_case", "in_sample_fit"}:
        # A bias reading at a declared size: the robust cells answer to their margin, and the
        # complete-case and constant-mechanism rows report the same endpoint with no verdict.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"margin {render(float(row.bias_margin))}, coverage {float(row.coverage):.4f}"
        )
    if family == "mechanism_term_necessity":
        # The full curve answers to the efficiency band, and the curve without the mechanism
        # term to an SE ratio below the calibration band.
        measured = f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        if _has_exact_efficiency(row):
            measured += (
                ", reported efficiency ratio "
                f"{_interval(row.efficiency_reported_ci_lower, row.efficiency_reported_ci_upper)}"
            )
        return measured
    if family in {"clustered_calibration", "weighted_calibration"}:
        return (
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
        )
    if family == "spread":
        # A diagnostic of a plug-in curve: the ratio of its standard error to the empirical
        # spread, and the coverage of its interval.  No margin reads either one.  A reading
        # published without a bootstrap interval (``projection-methods``) prints its point ratio.
        if math.isnan(float(row.se_ratio_ci_lower)):
            return (
                f"SE ratio {render(float(row.se_ratio))}, "
                f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
            )
        return (
            f"plug-in SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
        )
    if family == "binding_witness":
        # The two shares the witness reads.
        return (
            f"exceeds-bound share {render(float(row.exceeds_share))}, "
            f"moved share {render(float(row.moved_share))}"
        )
    if family == "reported_calibration":
        # A reported cell has no bootstrap SE-ratio interval, so the point ratio is printed.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family == "fold_evaluated_reporting":
        # X11 PR F1: the fold-evaluated report's bias beside the stacked report on the same
        # draws. Its rows carry no bootstrap SE-ratio interval, and no margin reads them.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"paired error difference {render(float(row.paired_error_difference))}"
        )
    if family == "target_distinction":
        # X11 PR F2: the in-sample fit read against the fold-average target of the same draw.
        # Its rows carry no bootstrap SE-ratio interval, and no margin reads them.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"truth-gap SD / error SD {render(float(row.truth_gap_sd_ratio))}, "
            f"grid disagreement {render(float(row.mean_grid_disagreement))}"
        )
    if family == "weak_limit_necessity":
        # X11 PR F2: the weak-limit pair, with the flip share and the targeted arm's bias on
        # settled and flipped draws, which the summary writes on both rows of the pair.
        measured = (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
        )
        if str(row.cell).endswith("__targeted"):
            measured += (
                f", flip share {render(float(row.weak_limit_flip_share))}, "
                f"bias on settled draws {render(float(row.weak_limit_settled_bias))} SD, "
                f"on flipped draws {render(float(row.weak_limit_flipped_bias))} SD"
            )
        return measured
    if family == "conservative_coverage":
        # X11 PR G: a positive answers to its bias leg and its coverage floor, a control to a
        # coverage ceiling. The SE ratio is published beside them, and no verdict reads it.
        measured = f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
        if str(row.role) == "positive":
            measured = (
                f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
                f"margin {render(float(row.bias_margin))}, {measured}"
            )
        return f"{measured}, SE ratio {render(float(row.se_ratio))}"
    if family == "rule_margin_diagnostic":
        # X11 PR H: the four summary columns of the margin diagnostic, with no verdict.
        return (
            f"limit disagreement {render(float(row.mean_limit_disagreement))}, "
            f"near-tie share {render(float(row.mean_near_tie_share))}, "
            f"min arm share {render(float(row.mean_min_arm_share))}, "
            f"lost-arm share {render(float(row.lost_arm_share))}"
        )
    if family in {"optimal_target_control", "weighted_target_control"}:
        # X11 PR I and X11 (f3): the control answers to a coverage ceiling on a value other than
        # its fit's target. Its coverage of the realized rule value and its mean regret are
        # published beside it, read by no verdict.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}, mean regret "
            f"{render(float(row.mean_regret))}, coverage of the realized rule value "
            f"{render(float(row.rule_value_coverage))}"
        )
    if family == "exceptional_law_report" and not hasattr(row, "mean_regret"):
        # P1 part (c): the learned-rule value's report at the exceptional law, with no verdict
        # and no regret columns. Its declared reading is printed beside the coverage.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}, reading: {row.reading}"
        )
    if family in {"estimated_g_report", "exceptional_law_report"}:
        # X11 PR I: the two reports of the optimal value, with no verdict. Their rows carry no
        # bootstrap SE-ratio interval, so the point ratio is printed.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}, mean regret "
            f"{render(float(row.mean_regret))}, against the realized rule value coverage "
            f"{render(float(row.rule_value_coverage))} and SE ratio "
            f"{render(float(row.rule_value_se_ratio))}, rule disagreement "
            f"{render(float(row.min_rule_disagreement))} to "
            f"{render(float(row.max_rule_disagreement))}"
        )
    if family in {"contrast_covariance", "independent_se_diagnostic"}:
        # X11 PR G: a contrast read at another SE. Its rows carry no bootstrap SE-ratio
        # interval, so the point ratio is printed beside the coverage interval.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family == "unbounded_fit":
        # The unbounded fit's accuracy, and the RMSE of both fits on the same draws.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"RMSE {render(float(row.rmse))}, bounded RMSE {render(float(row.bounded_rmse))}"
        )
    if family == "oracle_comparison":
        # P1 part (b): a mean log ISE ratio and the one-sided 99% bound its role reads, a
        # positive's upper bound and a control's lower bound, each beside its margin.  A
        # diagnostic row prints the mean and its spread.
        measured = f"mean log ratio {render(float(row.ratio_mean))}"
        if str(row.role) == "control":
            return f"{measured}, 99% lower {render(float(row.ratio_lower))}, margin {render(float(row.margin))}"
        if str(row.role) == "positive":
            return f"{measured}, 99% upper {render(float(row.ratio_upper))}, margin {render(float(row.margin))}"
        return f"{measured}, SD {render(float(row.ratio_sd))}"
    if family in {"nuisance_error", "oracle_hessian"}:
        # Reported means: an L2 error or its product, or the share of positive-definite
        # oracle Hessians.  No margin reads either.
        return f"mean {render(float(row.mean_estimate))}"
    if family == "structural_comparison":
        # ``blip-projection``: StructuralNestedMean beside the projection, reported with no
        # verdict.  The rows hold no SE-ratio interval, so the bias interval and the point
        # SE ratio are what a reader compares.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family == "diagnostic":
        # The paired EP-minus-TMLE difference at a fixed basis, reported with no verdict.
        return f"mean difference {_interval(row.bias_ci_lower, row.bias_ci_upper)}"
    if family in {"calibration", "risk_comparison", "stability"}:
        # ``ep-assessment``'s readings: a mean with its 99% interval, or a share with its
        # Clopper-Pearson lower end, beside the threshold its role reads.
        measured = f"reading {render(float(row.reading))}"
        if pd.notna(row.reading_upper):
            measured += f", 99% interval {_interval(row.reading_lower, row.reading_upper)}"
        else:
            measured += f", 99% lower {render(float(row.reading_lower))}"
        if str(row.role) != "diagnostic" and pd.notna(row.threshold):
            measured += f", threshold {render(float(row.threshold))}"
        return measured
    if family in {"iterated_mean_difference", "one_step_walk"}:
        # hazard-msm (X70 part (d)), and hazard-multinode's one-step walk (X70 part (a)):
        # reported with no verdict.  A paired difference prints its
        # SD over the efficiency-bound SE, a fit row its coverage and SE ratio, and the curve
        # row the share of draws whose iterated-mean risk curve decreases.
        cell = str(row.cell)
        if pd.notna(getattr(row, "paired_sd_over_bound", float("nan"))):
            return (
                f"paired SD over bound {render(float(row.paired_sd_over_bound))}, mean "
                f"difference {_interval(row.bias_ci_lower, row.bias_ci_upper)}"
            )
        if cell.endswith("__iterated_curve_decrease"):
            return (
                f"decreasing share {render(float(row.rejection_rate))}, 99% interval "
                f"{_interval(row.rejection_ci_lower, row.rejection_ci_upper)}"
            )
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family == "submodel_witness":
        # X5: a two-arm coverage witness, each arm read on its coverage interval.
        return f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"
    if family in {"learner_ladder", "learner_drift", "learner_drift_tuning"}:
        # ``learner-assessment-point`` (X130): a reading's mean beside the share of data sets
        # that reject (the ladder) or lie beyond tau (drift), with its 99% interval.  A base
        # fit prints its bias and coverage; the tuning rows' rule reads both cells together.
        cell = str(row.cell)
        if cell.endswith("__base"):
            return (
                f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
                f"coverage {render(float(row.coverage))}"
            )
        if cell.endswith("__blind_spot"):
            return f"stated on a share {render(float(row.mean_estimate))} of data sets"
        if cell.endswith("__scaled_top"):
            return f"mean rho {render(float(row.mean_estimate))}"
        if family == "learner_drift_tuning":
            return f"mean Delta(1/2) {render(float(row.mean_estimate))} SE"
        share = "rejection rate" if family == "learner_ladder" else "share beyond 0.1"
        mean = "mean rho" if family == "learner_ladder" else "mean Delta(1/2)"
        return (
            f"{share} {render(float(row.rejection_rate))}, 99% interval "
            f"{_interval(row.rejection_ci_lower, row.rejection_ci_upper)}, "
            f"{mean} {render(float(row.mean_estimate))}"
        )
    if family in {"dose_coverage", "dose_balance", "dose_oracle", "dose_ladder", "dose_drift"}:
        # ``learner-assessment-dose`` (X130 Part B): the share of data sets the tool flagged,
        # with its 99% interval, beside the mean of the reading behind the flag.  The base
        # fit of a drift data set prints its bias and coverage instead.
        cell = str(row.cell)
        if cell.endswith("__base"):
            return (
                f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
                f"coverage {render(float(row.coverage))}"
            )
        if cell.endswith("__scaled_top"):
            return f"mean rho {render(float(row.mean_estimate))}"
        if cell.endswith("__overfit_refused"):
            return f"refused on a share {render(float(row.mean_estimate))} of data sets"
        if family == "dose_drift" or cell.endswith("__drift"):
            return (
                f"mean Delta(1/2) {render(float(row.mean_estimate))} SE, mean interval "
                f"half-width {render(float(row.mean_std_error))} SE"
            )
        share = (
            f"rejection rate {render(float(row.rejection_rate))}, 99% interval "
            f"{_interval(row.rejection_ci_lower, row.rejection_ci_upper)}"
        )
        if family == "dose_ladder":
            return f"{share}, mean rho {render(float(row.mean_estimate))}"
        if cell in {"Q-ok__coverage", "Q-drop__coverage", "D1__coverage", "D1-C__coverage"}:
            return f"{share}, mean p-value {render(float(row.mean_estimate))}"
        if cell.endswith("__balance") and family != "dose_oracle":
            return f"{share}, mean largest absolute z {render(float(row.mean_estimate))}"
        return share
    if family in {"reassignment_rules", "reassignment_readings", "reassignment_entries"}:
        # ``learner-assessment-reassignment`` (X130 A3): a rule cell counts its samples toward
        # the rule, a reading cell counts the samples whose interval lies wholly outside its
        # band beside the mean reading, and an entry prints its direct simulation's status.
        cell = str(row.cell)
        replicates = int(row.replicates)
        count = round(float(row.rejection_rate) * replicates)
        if family == "reassignment_entries":
            return (
                f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)} "
                f"({render(float(row.standardized_bias))} SD), coverage "
                f"{render(float(row.coverage))}, SE ratio {render(float(row.se_ratio))}"
            )
        if family == "reassignment_rules":
            return f"{count} of {replicates} samples"
        if cell.endswith("__failed_refits"):
            return f"{count} of {replicates} samples withheld for failed refits"
        return (
            f"{count} of {replicates} samples outside the band, mean reading "
            f"{render(float(row.mean_estimate))}"
        )
    if family in _IWC_FAMILIES:
        # Read only through :func:`_iwc_measured`, which the property table calls for the one
        # study that declares these families; another study reusing a name must get its own.
        raise ValueError(
            f"{family!r} is rendered for {sorted(_IWC_SLUGS)} only; give this study its own branch"
        )
    if family.startswith("families_"):
        # ``learner-assessment-families`` (X130 Part D): a flag cell prints the share of data
        # sets flagged with its 99% interval; a nuisance-error row prints its mean over the data
        # sets; a direct-simulation row prints its bias, coverage and SE ratio.
        cell = str(row.cell)
        if "__error[" in cell:
            return f"mean L2 error {render(float(row.mean_estimate))}"
        if "__calslope[" in cell:
            return f"mean calibration slope {render(float(row.mean_estimate))}"
        if family == "families_direct":
            return (
                f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
                f"coverage {render(float(row.coverage))}, SE ratio {render(float(row.se_ratio))}"
            )
        if cell.endswith("__scaled"):
            return f"share whose rho did not move by 1.25: {render(float(row.mean_estimate))}"
        return (
            f"flag rate {render(float(row.rejection_rate))}, 99% interval "
            f"{_interval(row.rejection_ci_lower, row.rejection_ci_upper)}"
        )
    if family.startswith("longitudinal_"):
        # ``learner-assessment-longitudinal`` (X130 Part C): a direct-simulation row prints its
        # bias, coverage and SE ratio; every other row prints the share of data sets (or seeds)
        # flagged, with its 99% interval.
        if family == "longitudinal_direct":
            return (
                f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
                f"coverage {render(float(row.coverage))}, SE ratio {render(float(row.se_ratio))}"
            )
        return (
            f"flag rate {render(float(row.rejection_rate))}, 99% interval "
            f"{_interval(row.rejection_ci_lower, row.rejection_ci_upper)}"
        )
    if family == "dose_status":
        # Each pipeline's direct simulation, reported with no verdict.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {render(float(row.coverage))}, SE ratio {render(float(row.se_ratio))}"
        )
    if family == "learner_slow_status":
        # P-slow's direct simulation, reported with no verdict.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"coverage {render(float(row.coverage))}, SE ratio {render(float(row.se_ratio))}"
        )
    if family == "calibration_reading":
        # X5: a calibration row at a second size, reported with no verdict.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        )
    if family == "msm_cumulative_bound":
        # X338: the coverage of all draws of one arm, as in X340's family below.  The verdict is read
        # from ``gates.csv``.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}, "
            f"standardized bias {render(float(row.standardized_bias))}"
        )
    if family == "cumulative_bound_omission":
        # X340: the plug-in coverage and SE ratio of all draws of one arm.  The verdict is read
        # from ``gates.csv``, which also pairs the arms and reads the draws that keep an interval.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}, "
            f"standardized bias {render(float(row.standardized_bias))}"
        )
    if family == "cumulative_bound_rate":
        # X164-F5: one arm's plug-in coverage, SE ratio and bias in one cell; the verdict is
        # read from ``gates.csv``, which compares arms, so the row prints the arm's own numbers.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}, "
            f"standardized bias {render(float(row.standardized_bias))}"
        )
    if family in {"near_floor_binary", "near_floor_gaussian", "near_floor_reported"}:
        # ``dose-response-near-floor`` (X290): one pair's coverage, with its SE ratio beside it.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}"
        )
    if family in _FOLD_COVARIANCE_FAMILIES:
        # ``learned-rule-fold-covariance`` (X332): both statistics its gates and readings use.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"
        )
    if family in _REGRET_FAMILIES:
        # ``learned-rule-optimal-regret`` (X331): the coverage its gates read, and the coverage of
        # the same fits without the allowance.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"without the allowance {render(float(row.coverage_without))}"
        )
    projections = ("thin_projection_calibration", "replicate_projection_calibration")
    if family in projections and str(row.cell).split("__")[1] == "joint":
        # X319, X336: a joint test has no interval, so its row prints the rate it is gated on.
        return (
            f"rejection rate {_interval(row.rejection_ci_lower, row.rejection_ci_upper)} "
            f"at {render(float(row.nominal_size))}"
        )
    if family in (
        "near_floor_calibration",
        "clustered_thin_calibration",
        "few_rows_calibration",
        "clustered_arm_calibration",
        *projections,
        "thin_hazard_calibration",
        "silent_outcome_rule",
    ):
        # X231, X318, X327, X313, X319, X336, X343: the gated SE ratio is a root mean square and is in ``gates.csv``; this row prints
        # the coverage it gates and the mean-SE ratio every study publishes.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"mean-SE ratio {render(float(row.se_ratio))}"
        )
    if family == "outcome_floor":
        # X337: a gated row prints the interval of each of its gates, and another its coverage or bias.
        gates = _outcome_floor_gates().get(str(row.cell))
        if gates is not None:
            return gates
        if str(row.cell).split("__")[0] in {"pricing_2", "visits_fixed"}:
            return (
                f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
                f"mean-SE ratio {render(float(row.se_ratio))}"
            )
        spread = float(row.empirical_se)
        return (
            f"standardized bias {_interval(row.bias_ci_lower / spread, row.bias_ci_upper / spread)}"
        )
    if family == "slow_g_coverage":
        # X5 (IPSI): a slow-g rung, gated on its coverage's lower end or read; its bias is
        # published beside it against the rung's limit.
        return (
            f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}, "
            f"SE ratio {render(float(row.se_ratio))}, "
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}"
        )
    return f"SE ratio {_interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper)}"


#: The families of ``learned-rule-optimal-regret`` (X331).
_REGRET_FAMILIES = frozenset(
    {
        "regret_coverage",
        "regret_large_sample",
        "allowance_necessity",
        "regret_compositions",
        "regret_limits",
    }
)

#: The families of ``learned-rule-fold-covariance`` (X332).
_FOLD_COVARIANCE_FAMILIES = frozenset(
    {
        "settled_calibration",
        "unsettled_coverage",
        "contrast_calls",
        "rule_learner_coverage",
        "composition_coverage",
        "composition_contrasts",
        "coverage_limits",
        "term_necessity",
    }
)

#: The R1 ``riesz_tmle`` families (``riesz-point``, ``riesz-direct``, ``riesz-regimen``,
#: ``riesz-weak-overlap``) whose endpoints no other family prints. Their
#: ``interval_calibration``, ``reported`` and ``root_n_and_efficiency`` rows are recognised by
#: the control-variate ratio only those studies publish.
_RIESZ_FAMILIES = frozenset(
    {
        "union_bias",
        "regimen_bias",
        "coverage_floor",
        "oracle_condition",
        "paired_separation",
        "c1_edges",
        "direct_analytic_se",
        "unsolved_fits",
        "diagnostic_response",
        "ladder_bias",
        "outcome_limit",
        "representer_level",
        "representer_rate",
    }
)


def _riesz_measured(row: Any, family: str) -> str | None:
    """The endpoint of an R1 ``riesz_tmle`` cell, or ``None`` for any other study's row."""
    cv_ratio = getattr(row, "cv_ratio", float("nan"))
    if family not in _RIESZ_FAMILIES and not (
        family in {"interval_calibration", "reported", "root_n_and_efficiency"}
        and pd.notna(cv_ratio)
    ):
        return None

    def coverage() -> str:
        return f"coverage {_interval(row.coverage_ci_lower, row.coverage_ci_upper)}"

    if family in {"union_bias", "regimen_bias"}:
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"margin {render(float(row.bias_margin))}"
        )
    if family == "coverage_floor":
        return coverage()
    if family in {"ladder_bias", "root_n_and_efficiency"}:
        # ``riesz-direct``: the bias interval gates; the control-variate ratio is the n trend.
        return (
            f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, "
            f"margin {render(float(row.bias_margin))}, control-variate SE ratio "
            f"{render(float(row.cv_ratio))}"
        )
    if family == "outcome_limit":
        return f"mean statistic {render(float(row.mean))} SDs"
    if family == "representer_level":
        return f"mean error {render(float(row.mean))}, 99% upper bound {render(float(row.upper))}"
    if family == "representer_rate":
        return f"slope {render(float(row.slope))}"
    if family == "interval_calibration":
        # The verdict reads the control-variate leg (R1 plan 5.1); the empirical ratio is
        # printed beside it.
        return (
            f"control-variate SE ratio {_interval(row.cv_ci_lower, row.cv_ci_upper)}, "
            f"{coverage()}, empirical SE ratio {render(float(row.se_ratio))}"
        )
    if family == "oracle_condition":
        return f"variance ratio {render(float(row.mean))}, mean {render(float(row.upper))} SEs"
    if family == "paired_separation":
        return (
            f"absolute bias {_interval(row.raw_bias_lower, row.raw_bias_upper)}, "
            f"threshold {render(float(row.tau))}, exact limit {render(float(row.limit))}"
        )
    if family == "c1_edges":
        return f"low edge {render(float(row.mean))}, high edge {render(float(row.upper))}"
    if family == "direct_analytic_se":
        return f"mean SE ratio {render(float(row.mean))}"
    if family == "unsolved_fits":
        return f"unsolved share {render(float(row.mean))}"
    if family == "diagnostic_response":
        return (
            f"firing rate {render(float(row.firing_rate))}, 99% interval "
            f"{_interval(row.firing_ci_lower, row.firing_ci_upper)}, study statistics "
            f"{render(float(row.study_firing_rate))}"
        )
    # ``reported``: bias, coverage and SE ratio, with no verdict.
    return (
        f"bias {_interval(row.bias_ci_lower, row.bias_ci_upper)}, {coverage()}, "
        f"SE ratio {render(float(row.se_ratio))}"
    )


def _has_exact_efficiency(row: Any) -> bool:
    """Whether this result compares against an independently computed efficiency bound.

    Read per row, while the gate in ``tests/unit/test_method_evidence.py`` is per study.  A
    study whose bound covered some calibration cells and not others would render mixed
    language and still pass that gate; ``efficiency_bounds`` is keyed by plan and so covers
    every cell of a plan or none of them, which is what keeps the two consistent.
    """
    return hasattr(row, "efficiency_empirical_ci_lower") and pd.notna(
        row.efficiency_empirical_ci_lower
    )


#: The ``mtp-policy-variance`` families whose rows print coverage and the SE-ratio interval.
_POLICY_VARIANCE_FAMILIES = frozenset(
    {
        "policy_variance",
        "policy_calibration",
        "reporting_calibration",
        "sdr_default_pseudo",
        "tail_option",
    }
)

#: The ``small-sample-wald`` coverage families and their re-read rows, each judged or reported
#: on its two coverage legs, and the two cells whose verdict also reads the paired gain.
#: Mirrored from ``tests.studies.small_sample_wald``, which this module cannot import.
_TWO_LEG_FAMILIES = frozenset(
    {
        "corrected_coverage",
        "diagnosis_bounded",
        "diagnosis_continuous",
        "heldout_coverage",
        "reported",
        "control",
    }
)
_PAIRED_GAIN_CELLS = ("boundary_mean", "student_ey1")
#: The ``asymmetric-wald`` families, whose rows carry the tail counts.  A row of these families
#: with tail counts is that study's; mirrored from ``tests.studies.asymmetric_wald``.
_TAIL_FAMILIES = frozenset({"heldout_coverage", "owner_coverage", "reported", "control", "witness"})

#: Families whose per-cell verdict is the bias claim.  Mirrors the classification the gate in
#: ``tests/unit/test_method_evidence.py`` applies; a family missing from both fails there.
_BIAS_GATED = frozenset(
    {
        # ``learned-rule-ovb-limits`` (X11 (n2)): each limit end against its scale defect.
        "rule_bound_necessity",
        # ``in-sample-design-width`` (X237): a rule scored on its own rows, from 39 columns.
        "learned_rule_bias",
        "reporting_necessity",
        "categorical_probability_necessity",
        "cde_robustness",
        "double_robustness",
        "mechanism_requirement",
        "atom_necessity",
        "classifier_split",
        "branch_necessity",
        "cap_necessity",
        "competing_risk_recursion_necessity",
        "density_necessity",
        "fold_locality",
        "full_history_necessity",
        "inverse_necessity",
        "learner_weight_necessity",
        "mar_robustness",
        "missingness_necessity",
        "multi_arm",
        "response_mask_necessity",
        "outcome_history_necessity",
        "repeated_outcome_necessity",
        "robustness_contract",
        "policy_necessity",
        "preimage_necessity",
        "image_necessity",
        "jacobian_necessity",
        "projection_necessity",
        "randomizer_projection",
        "ratio_necessity",
        "rule_necessity",
        "selector_necessity",
        # ``deep-ltmle-stack`` (X94 part D): the stacked and true-mechanism arms' bias rows.
        "standardized_bias",
        "stratum_targeting_necessity",
        "survival_recursion_necessity",
        "targeting_necessity",
        "treatment_complete_case",
        "weight_necessity",
        "blip_feature_control",
        "bound_necessity",
        # X39: a positive's bias interval inside the margin, a control's outside it.
        "censoring_necessity",
        # X21: the estimated-mechanism bias cells, and the bias of the cube-root-rate ladder.
        "bias",
        "root_n_points",
        # X76: the bias controls and positives of the option studies.
        "instrument_slow_outcome",
        "trim_point",
        "trim_necessity",
        # X80: the bias positives and controls of ``option-ratio-trim-hazard``.
        "hazard_trim_point",
        "hazard_trim_necessity",
        "order_necessity",
        "order_double_robustness",
        "patience_bias",
        "ordered_late_confounder",
        "ordered_whole_path",
        # Fix-16: the bias positives and controls of ``known-mechanism-sample-weights``.
        "sample_bias",
        "target_reading_control",
        "sample_misspecified",
        "tilt_misspecified",
        "both_misspecified",
        # X7: the complete-case, unweighted and misweighted arms of the two-phase and
        # case-control studies, each a control read against the full-data truth.
        "design_bias",
        # X5: the mediation robustness cells, gated and read, on the bias of each effect.
        "mediation_robustness",
        "mediation_robustness_reading",
        # X5 (IPSI): the untilted treatment-model control and its readings, on the same bias.
        "g_targeting_necessity",
        "g_targeting_necessity_reading",
    }
)

#: The reported families of the stopping-rule studies (X76 (a)), which read a coverage.
_RULE_REPORTED = frozenset(
    {
        "plain_interval",
        "relative_reference",
        "necessity_reference",
        "contrast_residual",
        "step_bound",
    }
)

#: The reported families of the X76 option studies, which carry the diagnostic role.
_X76_REPORTED = frozenset(
    {
        "instrument_slow_outcome_ladder",
        "instrument_reference",
        "instrument_parametric",
        "pooled_outcome",
        "trim_reported",
        "hazard_trim_reported",
        "markov_reported",
        "reported_estimate",
    }
)

#: The generated blocks a study section carries, and the renderer for each.
GENERATED = {
    "accuracy": accuracy_table,
    "agreement": agreement_table,
    "properties": property_table,
}


def _one_wrong(rows: pd.DataFrame) -> list[str]:
    """Separate the validity and conservatism checks from the first-order controls."""
    gated = rows[rows.property == "one_wrong_inference"].set_index("cell", verify_integrity=True)
    figures = []
    for cell, label in descriptions.ONE_WRONG_EXAMPLES.items():
        row = gated.loc[cell]
        projected = render(row.projected_se_ratio) if pd.notna(row.projected_se_ratio) else "n/a"
        figures.append(
            (
                label,
                render(row.se_ratio),
                _interval(row.se_ratio_ci_lower, row.se_ratio_ci_upper),
                projected,
                render(row.coverage),
                f"{int(row.nonconverged_fits)}/{int(row.replicates)}",
                _verdict(row.passed),
            )
        )
    lines = [
        "With a wrong outcome regression, the known mechanism tests validity. The two fitted",
        "mechanisms test whether the reported standard error is conservative. A pass there",
        "means the interval is wider than needed. Projection is a diagnostic calculation.",
        "",
        *_table(
            (
                "ATE mechanism",
                "SE ratio",
                "99% interval",
                "projected ratio",
                "coverage",
                "nonconverged",
                "rule",
            ),
            figures,
        ),
        "",
        "The controls test whether bias persists when one regression converges slowly.",
        "A pass detects the predicted error. It gives no assurance of valid inference.",
        "The growth interval is the change in standardized bias from the smallest to the largest size,",
        "signed so that a positive value is growth in the predicted direction.",
        "",
    ]
    controls = []
    for stem, label in (
        ("q_wrong_g_slow", "Slow mechanism"),
        ("q_slow_g_wrong", "Slow outcome regression"),
    ):
        for n in (1000, 4000, 16000):
            row = gated.loc[f"{stem}_n{n}__ate__first_order"]
            controls.append(
                (
                    label,
                    "ATE",
                    str(n),
                    render(row.standardized_bias),
                    render(row.coverage),
                    str(int(row.nonconverged_fits)),
                    _verdict(row.passed),
                )
            )
        growth = gated.loc[f"{stem}__ate__growth"]
        controls.append(
            (
                label,
                "ATE growth",
                "all",
                _interval(growth.growth_ci_lower, growth.growth_ci_upper),
                "n/a",
                "n/a",
                _verdict(growth.passed),
            )
        )
    for arm in (0, 1):
        row = gated.loc[f"mar_q_wrong_pi_slow__ey{arm}__first_order"]
        controls.append(
            (
                "Slow response mechanism",
                f"Arm {arm}",
                str(int(row.n)),
                render(row.standardized_bias),
                render(row.coverage),
                str(int(row.nonconverged_fits)),
                _verdict(row.passed),
            )
        )
    return [
        *lines,
        *_table(
            (
                "Setting",
                "target",
                "n",
                "bias in SDs or 99% growth interval",
                "coverage",
                "nonconverged",
                "rule",
            ),
            controls,
        ),
        "",
        "For missing outcomes the two arm means are controls. The ATE is descriptive.",
        "Fits that did not converge remain in the reported results.",
    ]


def _score_summary(data: dict[str, pd.DataFrame]) -> str:
    primary = data["performance"]
    rows = data["properties"]
    counts = [f"{int(primary.passed.sum())} of {len(primary)} primary checks passed."]
    if not rows.empty:
        scored = rows[rows.role != "diagnostic"]
        passed = scored.passed & scored.property_passed
        noun = "check" if len(scored) == 1 else "checks"
        counts.append(
            f"{int(passed.sum())} of {len(scored)} scored property {noun} passed both individually and within their family."
        )
        if scored.role.nunique() > 1:
            for role in ("positive", "control"):
                mask = scored.role == role
                if mask.sum() == 1:
                    status = "passed" if passed[mask].item() else "failed"
                    counts.append(f"The {role} check {status} under the joint rule.")
                elif mask.any():
                    counts.append(
                        f"{int(passed[mask].sum())} of {int(mask.sum())} {role} checks passed."
                    )
        if len(rows) > len(scored):
            counts.append(
                f"The other {len(rows) - len(scored)} rows are diagnostics without a verdict."
            )
    return " ".join(counts)


def _decision(row: Any) -> str:
    return "passes" if row.passed else "fails"


def _limit(value: float, bound: float) -> str:
    side = "above" if value > bound else "below"
    if value == bound:
        return f"{render(value)}, at the limit"
    return f"{render(value)} ({render(abs(value - bound))} {side} {render(bound)})"


def _page_link(label: str, target: str) -> str:
    """A link relative to the generated study page."""
    return f"[{label}]({target})"


def _study_reading(record: StudyRecord, data: dict[str, pd.DataFrame]) -> list[str]:
    slug = record.slug
    primary = data["performance"]
    rows = data["properties"]
    cells = rows.set_index(["property", "cell"], verify_integrity=True)

    def cell(family: str, name: str) -> Any:
        return cells.loc[(family, name), :]

    def margin(name: str) -> float:
        return float(citation(record, "margin:" + name, data, render))

    if slug == "drtmle-one-wrong":
        return _one_wrong(rows)
    if slug == "canonical-drtmle":
        rung = cell("double_robust_contraction", "treatment_correct_n1500")
        return [
            f"With a wrong outcome regression at n = 1,500, the coverage check {_decision(rung)}.",
            f"The interval covered the truth in {round(rung.coverage * rung.replicates)} of {int(rung.replicates)} draws ({render(rung.coverage)}).",
            f"The lower 99% bound is {_limit(rung.coverage_ci_lower, margin('coverage_floor'))}.",
            *(
                f"At n = {size:,} the same check {_decision(cell('double_robust_contraction', f'treatment_correct_n{size}'))}."
                for size in (3000, 6000)
            ),
            "The slope uses its own budget.",
        ]
    if slug == "canonical-multi-arm-drtmle":
        bias = cell("double_robustness", "treatment_correct")
        cal = cell("interval_calibration", "correctly_specified")
        floor = margin("coverage_floor")
        lines = [
            f"With only the treatment model correct, the pooled fit {_decision(bias)} the bias check at n = 2,000.",
            f"The upper bias bound is {_limit(bias.bias_ci_upper, bias.bias_margin)}.",
            f"Calibration {_decision(cal)}. The lower SE-ratio bound is {_limit(cal.se_ratio_ci_lower, margin('calibration_se_ratio_lower'))}.",
        ]
        for family, key, label in (
            (
                "double_robust_contraction",
                "outcome_correct_n4000",
                "check with only the outcome model correct at n = 4,000",
            ),
            ("root_n_and_efficiency", "n_500", "size check at n = 500"),
        ):
            rung = cell(family, key)
            lines.append(
                f"The {label} {_decision(rung)} with a lower coverage bound of {_limit(rung.coverage_ci_lower, floor)}."
            )
        return lines
    if slug == "canonical-stratified-drtmle":
        truth = primary[primary.estimand == "ey[1][V=2]"].set_index(
            "implementation", verify_integrity=True
        )
        robustness = rows[
            (rows.property == "double_robustness") & rows.cell.str.endswith("__treatment_correct")
        ]
        marginal = cell("double_robustness", "marginal_ate__treatment_correct")
        lines = [
            f"The registered pooled fit has marginal ATE bias of {render(marginal.standardized_bias)} SD on {int(marginal.replicates)} draws.",
            f"With only the treatment model correct, {int(robustness.bias_equivalent.eq(False).sum())} of {len(robustness)} pooled checks fail bias equivalence.",
        ]
        for impl, label in (("cleverly-stratified-drtmle", "Python"), ("drtmle-r-stratified", "R")):
            arm = truth.loc[impl]
            lines.append(
                f"For the treated mean in stratum 2, {label} {_decision(arm)} with coverage {render(arm.coverage)} (lower bound {render(arm.coverage_ci_lower)})."
            )
        cal = cell("interval_calibration", "v2_ate__correctly_specified")
        pair = (
            data["equivalence"]
            .set_index(["scenario", "estimand"], verify_integrity=True)
            .loc[("stratified_both_correct", "ate[V=2]"), :]
        )
        return [
            *lines,
            f"The stratum 2 ATE calibration check {_decision(cal)}. The empirical efficiency ratio has an upper bound of {_limit(cal.efficiency_empirical_ci_upper, margin('efficiency_ratio_upper'))}.",
            "",
            f"The paired ATE comparison is {pair.comparison_conclusion}. Its calibration excess bound is {render(pair.calibration_excess_upper)}",
            f"against {render(pair.calibration_noninferiority_margin)} at resolution {render(pair.calibration_excess_resolution)}.",
            "The paired comparison asks whether the package matches R. The truth checks judge each implementation separately.",
        ]
    if slug == "multi-arm-mar-drtmle":
        ate = cell("interval_calibration", "ate__correctly_specified")
        band = cell("simultaneous_coverage", "arms__simultaneous_band")
        return [
            f"On {int(ate.replicates):,} draws the low versus high ATE {_decision(ate)} calibration.",
            f"The 99% SE-ratio interval runs from {_interval(ate.se_ratio_ci_lower, ate.se_ratio_ci_upper)}.",
            f"The simultaneous band {_decision(band)} its joint coverage check.",
            f"The proportion of draws covering all arm means together is {render(band.coverage)} (99% interval {_interval(band.coverage_ci_lower, band.coverage_ci_upper)}).",
        ]
    if slug == "canonical-multi-arm-ctmle-selector":
        cal = cell("interval_calibration", "correctly_specified")
        size = cell("root_n_and_efficiency", "n_500")
        null = cell("type_i_error", "sharp_null")
        control = cell("selector_necessity", "empty_control")
        paths = rows[(rows.property == "selector_necessity") & (rows.role == "positive")]
        return [
            f"On {int(size.replicates)} draws the n = 500 check {_decision(size)} with lower coverage bound {render(size.coverage_ci_lower)}.",
            f"On {int(null.replicates)} draws the sharp-null check {_decision(null)} with rejection rate {render(null.rejection_rate)} and upper bound {render(null.rejection_ci_upper)}.",
            f"Calibration {_decision(cal)}. The lower bounds are",
            f"{_limit(cal.coverage_ci_lower, margin('calibration_coverage_lower'))} for coverage and {_limit(cal.se_ratio_ci_lower, margin('calibration_se_ratio_lower'))} for the SE ratio.",
            "",
            f"Across properties, {int((~rows.loc[rows.role != 'diagnostic', 'passed']).sum())} checks fail individually. Of the {len(paths)} selector paths, {int((~paths.passed).sum())} fail the necessity test.",
            f"The empty control {_decision(control)} individually. Its family {'passes' if control.property_passed else 'fails'} the joint rule.",
            "",
            "These checks assess diagnostic intervals. Selection can change the fitted model,",
            "so the fixed-model calculation does not establish inference after selection.",
            f"{_page_link('F18', '../../roadmap.md#f18-selector-path-c-tmle-inference')} records that limitation.",
        ]
    if slug == "canonical-ctmle-sequences":
        lines = ["For the binary lasso sequence the coverage rule uses the lower confidence bound."]
        for row in (
            primary[primary.scenario == "binary_lasso"].sort_values("implementation").itertuples()
        ):
            label = "R" if row.implementation == "r-ctmle" else "Python"
            lines.append(
                f"{label} {_decision(row)} with coverage {render(row.coverage)}, lower bound {render(row.coverage_ci_lower)} and SE ratio {render(row.se_ratio)}."
            )
        return lines
    if slug == "canonical-ctmle-oat":
        return [
            f"The estimated design {_decision(cell('generated_design', 'estimated'))} calibration and the oracle design {_decision(cell('generated_design', 'oracle_design'))}.",
            f"These checks describe the shared design's plug-in uncertainty. {_page_link('F19', '../../roadmap.md#f19-outcome-adaptive-c-tmle-generated-design-inference')} tracks the missing inference result.",
        ]
    if slug == "ctmle-oat-per-arm-parametric":
        arm = cell("interval_calibration", "kappa_cubic__ey0__corrected")
        return [
            f"On `kappa_cubic` the untreated mean {_decision(arm)} calibration. Its SE ratio is {render(arm.se_ratio)}",
            f"with upper bound {_limit(arm.se_ratio_ci_upper, margin('calibration_se_ratio_upper'))}.",
            "This check concerns interval width. The named exception for the sparse arm applies only to this cell.",
        ]
    lines = [
        f"The lowest primary coverage is {render(primary.coverage.min())} and the largest absolute standardized bias is {render(primary.standardized_bias.abs().max())} SD."
    ]
    if slug == "stratified-drtmle-foldwise":
        return [
            *lines,
            "The ladder tests whether bias contracts as the sample grows. The primary checks assess accuracy at one size.",
            f"For the marginal ATE the log-bias slope is {render(cell('stratified_contraction', 'marginal_ate__rate_treatment_correct').slope)} with only the treatment model correct.",
        ]
    if slug == "drtmle-foldwise":
        pooled = cell("fold_locality", "ate__pooled")
        spline = cell("double_robustness", "ate__spline_qr")
        return [
            *lines,
            f"The pooled control {_decision(pooled)} its leakage test, with coverage {render(pooled.coverage)}.",
            "A control pass means the test detects bias from sharing information across folds.",
            f"The outcome-reduction spline {_decision(spline)} with coverage {render(spline.coverage)} and SE ratio {render(spline.se_ratio)}.",
        ]
    if slug == "multi-arm-drtmle-foldwise":
        lines.append(
            f"The primary SE-ratio intervals span {_interval(primary.se_ratio_ci_lower.min(), primary.se_ratio_ci_upper.max())}."
        )
    for row in rows.sort_values("cell").itertuples():
        model = "outcome" if row.cell == "outcome_correct" else "treatment"
        lines.append(
            f"With only the {model} model correct, the ATE {_decision(row)} the bias check with standardized bias {render(row.standardized_bias)} SD and coverage {render(row.coverage)}."
        )
    return lines


def _pilot_reading() -> list[str]:
    from tests.studies import drtmle_foldwise_properties as pilot

    source = "https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/drtmle_foldwise_properties.py"
    biases = pilot.STRATIFIED_TC_PILOT
    return [
        f"The [`STRATIFIED_TC_PILOT`]({source}) sizing record at commit `4884d8b96b1` for `pilot_b.csv` uses 200 paired draws at n = {pilot.STRATIFIED_N:,}.",
        f"With only the treatment model correct, foldwise bias was {biases['marginal_ate'][0]:+.2f} SD overall and {biases['v1_ate'][0]:+.2f} SD in stratum 1.",
        f"The sizing cutoff was {pilot.STRATIFIED_TC_GATE} SD, so this study tested the outcome-correct regime instead.",
        f"D03 describes pooled reductions. D13 covers the registered {_page_link('foldwise results', 'stratified-dr-tmle-foldwise.md')}, including the later treatment-correct ladder.",
    ]


def _case_control(data: dict[str, pd.DataFrame], upper: float) -> list[str]:
    primary = data["performance"]
    props = data["properties"]

    def span(group: pd.DataFrame, column: str) -> str:
        return _interval(group[column].min(), group[column].max())

    lines = [
        f"Primary coverage ranges from {span(primary, 'coverage')} and the SE ratio from {span(primary, 'se_ratio')}.",
        f"The largest absolute standardized bias is {render(primary.standardized_bias.abs().max())} SD.",
    ]
    if props.empty:
        return [
            *lines,
            "This smaller study reports accuracy only. It adds no support row or separate calibration test.",
        ]
    positive = props[props.role == "positive"]
    figures = []
    for code, label in (("design_i_", "Independent sampling"), ("design_ii_", "Matched sampling")):
        group = positive[positive.cell.str.startswith("case_control_" + code)]
        figures.append(
            (
                label,
                str(len(group)),
                span(group, "se_ratio"),
                span(group, "coverage"),
                str(int(group.passed.sum())),
            )
        )
    lines.extend(
        [
            "",
            "Calibration requires both full 99% intervals to lie inside their bands.",
            "The ranges compare point estimates across all positive checks, including those that passed.",
            "",
            *_table(("Design", "checks", "SE ratio", "coverage", "passed"), figures),
            "",
        ]
    )
    for row in positive[~positive.passed].sort_values("cell").itertuples():
        design, j, target = (
            row.cell.removeprefix("case_control_design_").removesuffix("__gated").split("_")
        )
        name = {
            "ey0": "untreated mean",
            "ey1": "treated mean",
            "rr": "log risk ratio",
            "ate": "ATE",
        }[target]
        lines.append(
            f"In design {design.upper()} with J = {j[1:]}, the {name} fails calibration. Its SE ratio is {render(row.se_ratio)}, with an upper bound of {_limit(row.se_ratio_ci_upper, upper)}."
        )
    controls = []
    for suffix, label in (
        ("shrunken_se_control", "Shrunken standard error"),
        ("noise_control", "Added noise"),
    ):
        group = props[props.cell.str.endswith(suffix)]
        controls.append(
            (label, str(len(group)), span(group, "se_ratio"), render(group.se_ratio_ci_upper.max()))
        )
    return [
        *lines,
        "",
        "The controls check whether the study detects artificially small standard errors or extra noise.",
        "For these controls, an upper bound below the calibration band shows that the reported error is too small.",
        "",
        *_table(("Control", "checks", "SE ratio", "largest upper bound"), controls),
    ]


RESULT_STUDIES = frozenset(
    [
        "drtmle-one-wrong",
        "canonical-drtmle",
        "canonical-multi-arm-drtmle",
        "canonical-stratified-drtmle",
        "multi-arm-mar-drtmle",
        "canonical-multi-arm-ctmle-selector",
        "drtmle-foldwise",
        "drtmle-foldwise-n1500",
        "multi-arm-drtmle-foldwise",
        "stratified-drtmle-foldwise",
        "canonical-ctmle-sequences",
        "canonical-ctmle-oat",
        "ctmle-oat-per-arm-parametric",
        "case-control-known-prevalence",
        "case-control-known-prevalence-small",
    ]
)


def interval_tables(record: StudyRecord) -> list[str]:
    """Conditional diagnostics, supplementary checks and paired historical decisions."""
    table = pd.read_csv(record.artifact("gates.csv")).set_index("cell", verify_integrity=True)

    def number(x: float) -> str:
        return "n/a" if pd.isna(x) else render(float(x))

    diagnostics = []
    checks = []
    for cell, row in table.iterrows():
        stem, _, kind = cell.rpartition("__")
        if kind == "diagnostics":
            diagnostics.append(
                (
                    f"`{stem}`",
                    number(row.lost),
                    number(table.at[stem + "__flag_share", "value"]),
                    *(
                        number(row[k])
                        for k in [
                            "value",
                            "se_sd",
                            "se_rmse",
                            "shift",
                            "below",
                            "above",
                            "flagged_base",
                            "flagged_reported",
                        ]
                    ),
                )
            )
        elif kind in {
            "reported",
            "length",
            "supported",
            "unflagged",
            "parts",
            "flag_share",
        } and pd.notna(row["value"]):
            if kind == "flag_share" and pd.isna(row.passed):
                continue
            checks.append(
                (
                    f"`{stem}`",
                    kind.replace("_", " "),
                    number(row["value"]),
                    number(row["count"]),
                    number(row.lower),
                    number(row.upper),
                    "descriptive" if pd.isna(row.passed) else _verdict(row.passed),
                )
            )
    lines = [
        "The conditional estimates describe selected fits. A missing reading (n/a) has no applicable sample or limit. The two flagged columns give coverage before and after the addition.",
        "",
        *_table(
            (
                "Contrast",
                "Withheld or lost",
                "Flagged share",
                "Supported fits",
                "SE / SD",
                "SE / RMSE",
                "Shift / SD",
                "Below",
                "Above",
                "Flagged before",
                "Flagged after",
            ),
            diagnostics,
        ),
        "",
        "The count is the size of a selected subset or the number checked against the independent calculation of the variance parts. The parts value counts matches. Bounds use 99% confidence.",
        "",
        *_table(("Cell", "Check", "Value", "Count", "Lower", "Upper", "Verdict"), checks),
    ]
    if "old_reported_passed" in table:
        pairs = [
            (f"`{cell}`", _verdict(r.old_reported_passed), _verdict(r.passed))
            for cell, r in table.dropna(subset=["old_reported_passed", "passed"]).iterrows()
        ]
        lines.extend(
            [
                "",
                "The former and current tests use the same fits. The former test reads the reported interval. The current test omits the added variance.",
                "",
                *_table(("Test", "Former", "Current"), pairs),
            ]
        )
    return lines


def _result_blocks(record: StudyRecord, data: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Interpret only records with an accompanying result section."""
    if record.named_sample_streams and record.artifact("gates.csv").exists():
        return {"intervals": interval_tables(record)}
    if record.slug == "few-cluster-point-estimands":
        from tests.diagnostics.x392_withheld_intervals.run import HERE
        from tests.studies import few_cluster_point_estimands as study

        diagnosis = pd.read_csv(HERE / "reading.csv")
        return {"replacement": study.replacement_tables(data["properties"], diagnosis)}
    if record.slug not in RESULT_STUDIES:
        return {}
    if record.slug.startswith("case-control-"):
        reading = _case_control(
            data, float(citation(record, "margin:calibration_se_ratio_upper", data, render))
        )
    else:
        reading = _study_reading(record, data)
    blocks = {"result": [_score_summary(data), "", *reading]}
    if record.slug == "drtmle-foldwise":
        blocks["pilot"] = _pilot_reading()
    return blocks


def _section(lines: list[str], anchor: str, document: object) -> tuple[int, int]:
    """The half-open line range of the level-one section ``anchor`` names."""

    def matches(line: str) -> bool:
        if not line.startswith("# "):
            return False
        heading = line[2:].strip()
        kept = "".join(
            character
            for character in heading.casefold()
            if character.isalnum() or character in " -_"
        )
        return heading.casefold() == anchor.casefold() or kept.strip().replace(" ", "-") == anchor

    start = next((index for index, line in enumerate(lines) if matches(line)), None)
    if start is None:
        raise LookupError(f"{document} has no level-one section {anchor!r}")
    stop = next(
        (
            index
            for index, line in enumerate(lines[start + 1 :], start=start + 1)
            if line.startswith("# ")
        ),
        len(lines),
    )
    return start, stop


def _replace_block(
    lines: list[str], name: str, rendered: list[str], bounds: tuple[int, int]
) -> tuple[bool, tuple[int, int]]:
    """Swap one sentinel-delimited block for freshly rendered table lines."""
    start, stop = bounds
    opening = _OPEN.format(name=name)
    head = next((index for index in range(start, stop) if lines[index].strip() == opening), None)
    if head is None:
        return False, bounds
    tail = next((index for index in range(head + 1, stop) if lines[index].strip() == _CLOSE), None)
    if tail is None:
        raise LookupError(f"{opening} is never closed by {_CLOSE}")
    replacement = [line + "\n" for line in rendered]
    changed = lines[head + 1 : tail] != replacement
    lines[head + 1 : tail] = replacement
    return changed, (start, stop + len(replacement) - (tail - head - 1))


#: The label every grid cell and study section carries while a comparator's runs are pending
#: (:attr:`~tests.studies.evidence.registry.StudyRecord.pending_reference`).  The owner's
#: rule: a method merges on its Python evidence, and the comparator study follows.
PENDING_LABEL = "Python property evidence, with comparator runs pending"


def fill(record: StudyRecord) -> list[str]:
    """Rewrite a study's generated tables and its measured values.  Returns what changed."""
    document = record.document_path
    lines = document.read_text(encoding="utf-8").splitlines(keepends=True)
    # Only this study's section.  The studies share one document, and searching the whole file
    # finds the first measured table whichever record asked -- so filling the second study
    # resolved the *first* study's quantity names against the second's artefacts, which fails
    # outright on a name the second does not report.  This is the same rule
    # ``tests.documents.pipe_table`` applies for the gate that reads these tables.
    bounds = _section(lines, record.anchor, document)
    refuse_partial(record.artifacts)
    data = load(record)
    changed: list[str] = []

    # Generated tables first.  Each replacement moves every later line, so the section bounds
    # are carried forward rather than recomputed against stale indices.
    for name, block in _result_blocks(record, data).items():
        moved, bounds = _replace_block(lines, name, block, bounds)
        if moved:
            changed.append(f"{name} reading updated")

    for name, renderer in GENERATED.items():
        rendered = renderer(record, data)
        if name == "agreement" and record.reference is None:
            rendered = []
        if name == "properties" and not record.property_cells:
            rendered = []
        moved, bounds = _replace_block(lines, name, rendered, bounds)
        if moved:
            changed.append(f"{name} table: {len(rendered)} line(s)")

    start, stop = bounds
    header = next(
        (
            index
            for index in range(start, stop)
            if [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
            == list(MEASURED_COLUMNS)
        ),
        None,
    )
    if header is None:
        raise LookupError(f"{document} has no measured-values table under {record.anchor!r}")

    for index in range(header + 2, stop):
        match = _ROW.match(lines[index].rstrip("\n"))
        if match is None:
            break
        quantity = match.group("quantity").strip("`")
        source = match.group("source")
        if (
            quantity.startswith(("margin:calibration_coverage_", "margin:calibration_se_ratio_"))
            and "interval_calibration" in record.property_cells
        ):
            rule = property_failures.rule_for("interval_calibration", record.properties())
            if rule is not None and rule.shared == "calibration_verdicts":
                source = descriptions.calibration_source(quantity, source, record.property_cells)
        rendered_value = citation(record, quantity, data, render)
        if rendered_value != match.group("value"):
            changed.append(f"{quantity}: {match.group('value')} -> {rendered_value}")
        lines[index] = f"| {match.group('quantity')} | {rendered_value} | {source} |" + (
            "\n" if lines[index].endswith("\n") else ""
        )
    for label, cells in descriptions.STUDY_SETUP.get(record.slug, {}).items():
        prefix = f"| {label} | "
        (index,) = (i for i in range(bounds[0], bounds[1]) if lines[i].startswith(prefix))
        lines[index] = prefix + " | ".join(cells) + " |\n"
    write_lines(document, "".join(lines))
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slug", help="only this study; default is every registered one")
    arguments = parser.parse_args()
    for record in registered():
        if arguments.slug and record.slug != arguments.slug:
            continue
        changed = fill(record)
        print(f"{record.slug}: {len(changed)} value(s) updated in {record.document}")
        for line in changed:
            print(f"  {line}")
    # The ledger reads the same committed tables, so a regeneration that moves a verdict moves
    # the ledger in the same run rather than leaving it for a second command nobody remembers.
    # Imported here because ``red_cells`` imports this module.
    from tests.studies.evidence import navigation, red_cells

    red_cells.report()
    # The navigation pages' registry-decided lists move when a study registers, which is when
    # this command runs.
    navigation.report()


if __name__ == "__main__":
    main()
