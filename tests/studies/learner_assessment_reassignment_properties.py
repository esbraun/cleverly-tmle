"""The property families of the reassignment study (``learner-assessment-reassignment``).

No key is fitted here. The declared run committed its rows under
``tests/canonical/learner_assessment_reassignment/run``, and :func:`generate_property_rows` maps
them onto the framework's property rows, so ``properties.csv`` is a function of the committed run
alone and regenerates exactly. Three families
(:data:`~tests.studies.learner_assessment_reassignment_record.PROPERTY_CELLS`):

- ``reassignment_rules``: one cell per rule of :mod:`tests.studies.learner_assessment_reassignment`,
  one row per sample of the arm it gates. ``rejected`` is the sample's count toward the rule: a
  false alarm (``__false_alarm``), a right-signed confident fail that the tool did not withhold
  (``__detect``), a right-signed fail or a withheld sample (``__c1``), a plain confident fail
  (``__plain_fail``) or a standard-error ratio below its band (``__below``); ``estimate`` is the
  bias in SD units on the keep, detection and c1 cells, the ratio on ``__below``, and the count
  itself elsewhere.
- ``reassignment_readings``: every arm's shipped readings (``estimate`` the reading, ``std_error``
  its interval's half-width over 1.96, ``rejected`` the interval wholly outside its band), its
  failed refits, and the plain readings of the c2 arms. Recorded.
- ``reassignment_entries``: each entry simulation's ``psi`` and SE per draw against the law's
  exact ATE. Recorded; the false-alarm rules read their statuses.

:func:`rule_verdicts` recomputes every rule from these rows: the rule cells' counts against the
declared caps and minimums, and the rule cells themselves against the readings and entries, so a
rule cell that disagrees with the readings it summarizes fails its rule.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learner_assessment_laws as laws
from tests.studies import learner_assessment_reassignment as study
from tests.studies import learner_assessment_reassignment_record as record
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    finish,
)
from tests.studies.learner_assessment_reassignment_record import (
    ENTRY_FAMILY,
    PROPERTY_CELLS,
    READING_FAMILY,
    RULE_FAMILY,
    STUDY,
)

#: A lost sample is not expected; the accounting reads any loss as a red cell.
FAILURE_BOUND = 0.0
#: The draw-level statistic the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
_Z = 1.959963984540054
#: Each reading's truth: no bias, a ratio of one, nominal coverage.
_TRUTH: Mapping[str, float] = {"bias": 0.0, "se_ratio": 1.0, "coverage": 0.95}


def _row(
    family: str,
    cell: str,
    replicate: int,
    n: int,
    requested: int,
    *,
    truth: float,
    estimate: float,
    std_error: float,
    rejected: bool,
    role: str = DIAGNOSTIC_ROLE,
) -> dict[str, Any]:
    return {
        "property": family,
        "cell": cell,
        "role": role,
        "replicate": int(replicate),
        "n": int(n),
        "requested_replicates": int(requested),
        "failed_replicates": 0,
        "truth": float(truth),
        "estimate": float(estimate),
        "std_error": float(std_error),
        "covered": int(not rejected),
        "rejected": int(bool(rejected)),
    }


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_rows(run: Path = record.RUN) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """The committed samples by arm and entry chunks by entry, refusing rows the schema loses.

    An error row has no readings, and a reading whose estimate lies outside its own interval
    would make the side of a confident fail unrecoverable from the estimate; neither occurs in
    the committed run, and either stops the mapping rather than being read as something else.
    """
    files = sorted(run.glob("*.jsonl"))
    committed = run.resolve() == record.RUN.resolve()
    if committed and record.rows_sha256(files) != record.RUN_ROWS_SHA256:
        raise RuntimeError(f"the rows under {run} do not hash to RUN_ROWS_SHA256")
    samples = {arm.name: _read(run / f"{arm.name}.jsonl") for arm in study.ARMS}
    entries = {entry.name: _read(run / f"{entry.name}.jsonl") for entry in study.ENTRIES}
    for arm, rows in samples.items():
        if study.incomplete(arm, rows) is not None:
            raise RuntimeError(f"{arm}: {study.incomplete(arm, rows)}")
        for row in rows:
            if study.errored(row):
                raise RuntimeError(f"{arm} sample {row['index']} raised; it has no readings")
            for source in ("shipped", "plain"):
                for name, reading in row[source].items():
                    if not reading["lower"] <= reading["estimate"] <= reading["upper"]:
                        raise RuntimeError(f"{arm} sample {row['index']}: {source} {name}")
    for name, chunks in entries.items():
        indices = sorted(int(chunk["chunk"]) for chunk in chunks)
        if indices != list(range(study.ENTRY_DRAWS // study.ENTRY_CHUNK)):
            raise RuntimeError(f"{name} holds chunks {indices}")
        if any(chunk.get("status", "ok") != "ok" for chunk in chunks):
            raise RuntimeError(f"{name} has an error chunk")
    return samples, entries


def _reading_rows(arm_name: str, row: Mapping[str, Any], count: int) -> list[dict[str, Any]]:
    arm = study.ARMS_BY_NAME[arm_name]
    index = int(row["index"])
    out = []
    plain = record.PLAIN_READINGS if arm_name in record.plain_arms() else ()
    for source, names, prefix in (
        ("shipped", record.SHIPPED_READINGS, ""),
        ("plain", plain, "plain_"),
    ):
        for name in names:
            reading = row[source][name]
            out.append(
                _row(
                    READING_FAMILY,
                    f"{arm_name}__{prefix}{name}",
                    index,
                    arm.n,
                    count,
                    truth=_TRUTH[name],
                    estimate=reading["estimate"],
                    std_error=(reading["upper"] - reading["lower"]) / (2.0 * _Z),
                    rejected=bool(reading["outside"]),
                )
            )
    out.append(
        _row(
            READING_FAMILY,
            f"{arm_name}__failed_refits",
            index,
            arm.n,
            count,
            truth=0.0,
            estimate=float(row["failed_refits"]),
            std_error=1.0,
            rejected=study.withheld(row),
        )
    )
    return out


def _entry_rows(entry: Any, chunks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    truth = float(laws.truth(entry.law, slope=study.SLOPE))
    out = []
    ordered = sorted(chunks, key=lambda chunk: int(chunk["chunk"]))
    pairs = [
        (psi, se) for chunk in ordered for psi, se in zip(chunk["psi"], chunk["se"], strict=True)
    ]
    for draw, (psi, se) in enumerate(pairs):
        out.append(
            _row(
                ENTRY_FAMILY,
                record.entry_cell(entry),
                draw,
                entry.n,
                study.ENTRY_DRAWS,
                truth=truth,
                estimate=psi,
                std_error=se,
                rejected=abs(psi - truth) > _Z * se,
            )
        )
    return out


def _rule_count(rule: Any, row: Mapping[str, Any], counted: bool) -> tuple[float, bool]:
    """A sample's ``(estimate, rejected)`` in its rule cell, from its row."""
    held = study.withheld(row)
    bias = float(row["shipped"]["bias"]["estimate"])
    if rule.kind == "false_alarm":
        fail = study.user_fail(row, se_ratio=counted) or held
        return float(fail), fail
    if rule.kind == "detect":
        return bias, study.right_signed(row) and not held
    if rule.kind == "c1":
        return bias, study.right_signed(row) or held
    if rule.kind == "keep":
        return bias, False
    if rule.kind == "c2":
        fail = study.confident_fail(row, plain=True)
        return float(fail), fail
    return float(row["shipped"]["se_ratio"]["estimate"]), study.se_ratio_below(row) and not held


def entry_statuses_from(entries: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Each entry's :func:`~tests.studies.learner_assessment_reassignment.entry_status`."""
    out = {}
    for entry in study.ENTRIES:
        chunks = sorted(entries[entry.name], key=lambda chunk: int(chunk["chunk"]))
        psi = [x for chunk in chunks for x in chunk["psi"]]
        se = [x for chunk in chunks for x in chunk["se"]]
        out[entry.name] = study.entry_status(
            psi, se, float(laws.truth(entry.law, slope=study.SLOPE))
        )
    return out


def property_rows_from(
    samples: Mapping[str, Sequence[Mapping[str, Any]]],
    entries: Mapping[str, Sequence[Mapping[str, Any]]],
) -> pd.DataFrame:
    """The property rows of the given run rows."""
    statuses = entry_statuses_from(entries)
    rows: list[dict[str, Any]] = []
    for rule in study.RULES:
        arm_name = rule.arms[0]
        arm = study.ARMS_BY_NAME[arm_name]
        counted = study.se_ratio_counted(arm_name, statuses)
        for row in samples[arm_name]:
            estimate, rejected = _rule_count(rule, row, counted)
            std_error = (
                (row["shipped"]["bias"]["upper"] - row["shipped"]["bias"]["lower"]) / (2.0 * _Z)
                if rule.kind in ("detect", "c1", "keep")
                else 1.0
            )
            rows.append(
                _row(
                    RULE_FAMILY,
                    record.rule_cell(rule),
                    int(row["index"]),
                    arm.n,
                    arm.count,
                    truth=1.0 if rule.kind == "se_ratio" else 0.0,
                    estimate=estimate,
                    std_error=std_error,
                    rejected=rejected,
                    role="positive",
                )
            )
    for arm in study.ARMS:
        for row in samples[arm.name]:
            rows += _reading_rows(arm.name, row, arm.count)
    for entry in study.ENTRIES:
        rows += _entry_rows(entry, entries[entry.name])
    frame = pd.DataFrame(rows)
    for family, declared in PROPERTY_CELLS.items():
        cells = set(frame.loc[frame["property"] == family, "cell"])
        if cells != set(declared):
            raise RuntimeError(f"{family} cells {sorted(cells ^ set(declared))} differ")
    return frame.loc[:, list(REPLICATE_COLUMNS)]


def generate_property_rows(*, n_jobs: int = STUDY_JOBS) -> pd.DataFrame:
    """The property rows of the committed run; ``n_jobs`` is unused, since nothing is fitted."""
    del n_jobs
    return property_rows_from(*run_rows())


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every cell, with its role, its size and its declared count."""
    out = []
    for rule in study.RULES:
        arm = study.ARMS_BY_NAME[rule.arms[0]]
        out.append(
            _cell_of(RULE_FAMILY, record.rule_cell(rule), arm.law, arm.n, arm.count, "positive")
        )
    for arm in study.ARMS:
        for cell in record.reading_cells(arm.name):
            out.append(_cell_of(READING_FAMILY, cell, arm.law, arm.n, arm.count, DIAGNOSTIC_ROLE))
    for entry in study.ENTRIES:
        out.append(
            _cell_of(
                ENTRY_FAMILY,
                record.entry_cell(entry),
                entry.law,
                entry.n,
                study.ENTRY_DRAWS,
                DIAGNOSTIC_ROLE,
            )
        )
    return tuple(out)


def _cell_of(family: str, cell: str, law: str, n: int, count: int, role: str) -> PropertyCell:
    return PropertyCell(
        property=family,
        cell=cell,
        dgp=law,
        outcome_learner=lambda: None,
        treatment_learner=lambda: None,
        n=n,
        replicates=count,
        seed=study.SEED,
        role=role,
        estimand="rejection_rate",
    )


# ---- the verdicts -----------------------------------------------------------------------------


def _cell(rows: pd.DataFrame, family: str, cell: str) -> pd.DataFrame:
    selected = rows.loc[(rows["property"] == family) & (rows["cell"] == cell)]
    return selected.sort_values("replicate")


def statuses_of(rows: pd.DataFrame) -> dict[str, Any]:
    """Each entry's status, from the entry cells."""
    out = {}
    for entry in study.ENTRIES:
        cell = _cell(rows, ENTRY_FAMILY, record.entry_cell(entry))
        if list(cell["replicate"]) != list(range(study.ENTRY_DRAWS)):
            out[entry.name] = {"bias": None, "se_ratio": None, "enters": False}
            continue
        truth = float(laws.truth(entry.law, slope=study.SLOPE))
        out[entry.name] = study.entry_status(list(cell["estimate"]), list(cell["std_error"]), truth)
    return out


def _flags(rows: pd.DataFrame, cell: str) -> pd.Series:
    return _cell(rows, READING_FAMILY, cell).set_index("replicate")


def expected_counts(rows: pd.DataFrame, rule: Any, statuses: Mapping[str, Any]) -> pd.Series:
    """The per-sample ``rejected`` the rule cell must hold, from the readings and the entries.

    The side of a confident fail is the side of the estimate, since every reading's estimate
    lies inside its interval (:func:`run_rows`).
    """
    arm = rule.arms[0]

    def reading(name: str) -> pd.DataFrame:
        return _flags(rows, f"{arm}__{name}")

    held = reading("failed_refits")["rejected"].astype(bool)
    bias, coverage = reading("bias"), reading("coverage")
    if rule.kind == "false_alarm":
        out = (bias["rejected"] == 1) | (coverage["rejected"] == 1)
        if study.se_ratio_counted(arm, statuses):
            out |= reading("se_ratio")["rejected"] == 1
        return out | held
    right = ((bias["rejected"] == 1) & (bias["estimate"] > study.BANDS_FOR["bias"][1])) | (
        (coverage["rejected"] == 1) & (coverage["estimate"] < study.BANDS_FOR["coverage"][0])
    )
    if rule.kind == "detect":
        return right & ~held
    if rule.kind == "c1":
        return right | held
    if rule.kind == "keep":
        return pd.Series(False, index=bias.index)
    if rule.kind == "c2":
        return (reading("plain_bias")["rejected"] == 1) | (
            reading("plain_coverage")["rejected"] == 1
        )
    ratio = reading("se_ratio")
    below = (ratio["rejected"] == 1) & (ratio["estimate"] < study.BANDS_FOR["se_ratio"][0])
    return below & ~held


def _reference(law: str, n: int, statuses: Mapping[str, Any]) -> float | None:
    if (law, n) in study.PMIS_BIAS:
        return study.PMIS_BIAS[(law, n)]
    status = statuses.get(study.Entry(law, n, "P-mis").name)
    return None if status is None or status.get("bias") is None else float(status["bias"])


def rule_readings(rows: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Each rule's counts and outcome from the property rows, keyed as ``verdicts.json``.

    ``passed`` is ``True`` when the rule holds as declared, ``False`` when it does not, and
    ``None`` when its arm is incomplete, its witness did not enter, or its rule cell disagrees
    with the readings it summarizes (``consistent``).
    """
    statuses = statuses_of(rows)
    out: dict[str, dict[str, Any]] = {}
    for rule in study.RULES:
        arm_name = rule.arms[0]
        arm = study.ARMS_BY_NAME[arm_name]
        cell = _cell(rows, RULE_FAMILY, record.rule_cell(rule)).set_index("replicate")
        complete = list(cell.index) == list(range(arm.count))
        expected = expected_counts(rows, rule, statuses) if complete else None
        consistent = (
            expected is not None
            and list(expected.index) == list(cell.index)
            and bool((expected.astype(int) == cell["rejected"]).all())
        )
        shown: dict[str, Any] = {"of": arm.count, "consistent": consistent}
        entry = statuses.get(study.Entry(arm.law, arm.n, arm.pipeline).name)
        count = int(cell["rejected"].sum())
        means = study.mean_interval(list(cell["estimate"])) if len(cell) > 1 else None
        if rule.kind == "false_alarm":
            cap = study.false_alarm_cap(arm.count)
            shown |= {
                "fails": count,
                "cap": cap,
                "se_ratio_counted": study.se_ratio_counted(arm_name, statuses),
                "passed": count <= cap,
            }
            if entry is not None and not entry["enters"]:
                shown["passed"] = None
        elif rule.kind in ("detect", "c1", "keep"):
            minimum = study.detect_minimum(arm.count)
            reference = _reference(arm.law, arm.n, statuses)
            keep = reference is not None and means is not None and means[1] >= reference / 3.0
            shown |= {"mean_bias": means, "reference": reference}
            if rule.kind == "keep":
                shown["passed"] = None if reference is None else bool(keep)
            else:
                detect = count >= minimum
                shown |= {"hits": count, "minimum": minimum}
                shown["passed"] = detect if rule.kind == "detect" else not detect and not keep
        elif rule.kind == "c2":
            cap = study.false_alarm_cap(arm.count)
            shown |= {"plain_fails": count, "cap": cap, "passed": count > cap}
        else:
            minimum = study.detect_minimum(arm.count)
            shown |= {"below": count, "minimum": minimum, "passed": count >= minimum}
        if not complete or not consistent:
            shown["passed"] = None
        out[rule.name] = shown
    return out


def rule_verdicts(rows: pd.DataFrame) -> dict[str, bool]:
    """Each rule on the property rows, ``True`` only when it holds as declared."""
    return {name: shown["passed"] is True for name, shown in rule_readings(rows).items()}


#: The cell each rule's verdict is written on.
RULE_CELLS: dict[str, tuple[str, str]] = {
    rule.name: (RULE_FAMILY, record.rule_cell(rule)) for rule in study.RULES
}


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: the declared rules on their cells, recorded readings elsewhere."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    summary["passed"] = True
    verdicts = rule_verdicts(rows)
    for rule, (family, cell) in RULE_CELLS.items():
        where = (summary["property"] == family) & (summary["cell"] == cell)
        summary.loc[where, "passed"] = bool(verdicts[rule])
    return finish(summary, rates)


# ---- the declared rules of the failure accounting --------------------------------------------


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(*cells: tuple[str, str]) -> pf.Reads:
    return lambda ctx, row: list(cells)


def _rules() -> tuple[pf.FamilyRule, ...]:
    # Not accountable: each rule reads a count over an arm's samples against a cap or a minimum,
    # or a mean against a reference, and the rule cell is checked against the arm's readings and
    # the entries; a lost sample has no candidate value the study can defend. The run lost none,
    # and ``FAILURE_BOUND`` is 0 in any case.
    clauses = []
    for rule in study.RULES:
        arm = rule.arms[0]
        reads = [(READING_FAMILY, cell) for cell in record.reading_cells(arm)]
        reads += [(ENTRY_FAMILY, record.entry_cell(entry)) for entry in study.ENTRIES]
        reads.append((RULE_FAMILY, record.rule_cell(rule)))
        clauses.append(
            pf.unaccountable_clause(
                f"{rule.name} on {record.rule_cell(rule)}",
                statistic="a count against a declared cap or minimum, or a mean against a reference",
                read=_verdict_read,
                applies=pf.cells(record.rule_cell(rule)),
                reads=_reads(*reads),
            )
        )
    return (
        pf.FamilyRule(
            families=frozenset({RULE_FAMILY}), shared="summarize_properties", clauses=tuple(clauses)
        ),
    )


#: The failure accounting's declared rules.
PROPERTY_RULES = _rules()


__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "RULE_CELLS",
    "declared_cells",
    "expected_counts",
    "generate_property_rows",
    "property_rows_from",
    "rule_readings",
    "rule_verdicts",
    "run_rows",
    "statuses_of",
    "summarize_properties",
]
