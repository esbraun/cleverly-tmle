"""The property families of the X130 Part D study (``learner-assessment-families``).

One family per kind of key (:data:`~tests.studies.learner_assessment_families.FAMILIES`), each
read in :func:`summarize_properties` by the declared rules of
:mod:`tests.studies._learner_assessment_families_rules` (X130 plan-D rev D3, section 5.3). A
row's ``rejected`` is the tool's flag on that data set (the history test at the law's target
mechanism, the family flag, a calibration slope, a control's mutated reading, an upward or
downward ladder rejection, an inexact rescaling); a direct simulation's row holds the estimate,
its SE and the truth; an error row (``__error[role]``, ``__calslope[role]``) holds a measured
nuisance error against the closed-form truth in ``estimate`` and is never a flag.

A key is ``(kind, pipeline, index, requested, stream)``; a direct simulation's ``pipeline`` is
``"<pipeline>@<n>"`` and its ``index`` a draw. Each key draws its own data set from
:func:`~tests.studies.learner_assessment_families.data_seed`, so a key's value is a function of
the key alone: the run checkpoints every key, resumes from the checkpoints, and splits into
shards without changing a row.

The screen and the pilot (plan 5.4) run on this loop with their counts on streams ``screen``
and ``pilot`` (:func:`stage_payloads`, :func:`screen_verdicts`, :func:`pilot_verdicts`).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from cleverly.validation._learner_assessment import DRIFT_TAU
from tests.parallel import STUDY_JOBS
from tests.studies import _learner_assessment_families_cells as cells
from tests.studies import _learner_assessment_families_laws as laws
from tests.studies import _learner_assessment_families_rules as rules
from tests.studies import learner_assessment_families as study
from tests.studies._learner_assessment_rules import rejection_interval
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.learner_assessment_families import (
    DECLARED,
    FAMILIES,
    PILOT,
    SCREEN,
    SMOKE,
    STUDY,
    PilotRecord,
    ScreenRecord,
)

#: A lost fit is not expected on any family; the accounting reads any loss as a red cell.
FAILURE_BOUND = 0.0
#: The draw-level statistic the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
#: The published file of the printed readings.
PRINTED_FILE = "printed.csv"
#: The checkpoint labels of the screen's and the pilot's loops.
STAGE_LABELS: Mapping[str, str] = {SCREEN: "properties/screen", PILOT: "properties/pilot"}
_Z = 1.959963984540054

#: Each law's calibration-slope name of its target mechanism.
SLOPE_TARGET: Mapping[str, str] = {
    "S": "mediated_treatment",
    "CS": "propensity",
    "L1": "propensity",
}

Key = tuple[str, str, int, int, str]


# ---- one key's rows ----------------------------------------------------------------------------


def _upward(rung: Mapping[str, Any] | None) -> bool:
    rung = rung or {}
    return bool(rung.get("rho", 0.0) > 1.0 and rung.get("pvalue", 1.0) < rules.LEVEL)


def _downward(rung: Mapping[str, Any] | None) -> bool:
    rung = rung or {}
    return bool(rung.get("rho", 1.0) < 1.0 and rung.get("pvalue", 1.0) < rules.LEVEL)


def scaled_exact(sample: Mapping[str, Any]) -> bool:
    """G4' and G9': one reading was recorded for the estimand, at the fit's own plug-in SE; the
    shipped rung's ``rho`` is the one recomputed at that SE on the recorded refits; and ``rho``
    at the SE scaled by 0.8 is ``rho / 0.8`` on the same refits."""
    rho, scaled = float(sample["rho"]), float(sample["scaled_rho"])
    shipped = float((sample.get("rung") or {}).get("rho", np.nan))
    fit_se = float(sample.get("fit_se", np.nan))
    recorded_se = float(sample.get("recorded_se", np.nan))
    return bool(
        sample.get("readings") == 1
        and np.isfinite(rho)
        and math.isclose(recorded_se, fit_se, rel_tol=1e-9)
        and math.isclose(shipped, rho, rel_tol=1e-9)
        and math.isclose(scaled, rho / cells.SE_SCALE, rel_tol=1e-9)
    )


def flags(kind: str, pipeline: str, sample: Mapping[str, Any]) -> list[bool]:
    """The flag of each flag cell of ``cell_names`` on one key's readings, in that order (the
    error rows that follow carry no flag)."""
    if kind in ("history", "history_small"):
        law = laws.law_of(pipeline)
        target = cells.target_flagged(sample, law)
        if kind == "history_small":
            return [target]
        slope = SLOPE_TARGET[law] in sample["calibration"]["flagged"]
        found = [target, bool(sample["history"]["flagged"]), slope]
        found += [bool(sample[name]["target_flagged"]) for name in cells.CONTROLS.get(pipeline, {})]
        return found
    if kind == "oracle":
        return [bool(sample["target_rejected"]), bool(sample["family_rejected"])]
    if kind == "ladder":
        return [
            _upward(sample.get("rung")),
            _downward(sample.get("rung")),
            not scaled_exact(sample),
        ]
    if kind == "drift":
        return [bool(sample["flagged"])]
    if kind == "direct":
        return []
    raise ValueError(f"{kind} has no flags")


def _row(kind: str, cell: str, index: int, requested: int, **values: Any) -> dict[str, Any]:
    rejected = bool(values.pop("rejected"))
    return {
        "property": FAMILIES[kind],
        "cell": cell,
        "role": role_of(FAMILIES[kind], cell),
        "replicate": index,
        "n": values.pop("n"),
        "requested_replicates": requested,
        "failed_replicates": 0,
        "covered": int(not rejected),
        "rejected": int(rejected),
        **values,
    }


def _error_rows(
    kind: str, name: str, index: int, requested: int, n: int, sample: Mapping[str, Any]
) -> list[dict[str, Any]]:
    errors = sample.get("errors", {})
    roles = laws.PIPELINES[name].roles
    out = []
    for field, truth in (("error", 0.0), ("calslope", 1.0)):
        for role in roles:
            value = errors[role]["l2" if field == "error" else "slope"]
            out.append(
                _row(
                    kind,
                    f"{name}__{field}[{role}]",
                    index,
                    requested,
                    n=n,
                    truth=truth,
                    estimate=float(value),
                    std_error=1.0,
                    rejected=False,
                )
            )
    return out


def key_rows(
    kind: str, pipeline: str, index: int, requested: int, sample: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The property rows of one key's readings, one per cell it writes."""
    names = study.cell_names(kind, pipeline)
    if kind == "direct":
        name, size = pipeline.split("@")
        truth = laws.truth(name)
        psi, se = float(sample["psi"]), float(sample["se"])
        first = _row(
            kind,
            names[0],
            index,
            requested,
            n=int(size),
            truth=truth,
            estimate=psi,
            std_error=se,
            rejected=abs(psi - truth) > _Z * se,
        )
        return [first, *_error_rows(kind, name, index, requested, int(size), sample)]
    n = study.SMALL_N if kind == "history_small" else laws.SIZES[laws.law_of(pipeline)]
    found = flags(kind, pipeline, sample)
    rows = [
        _row(
            kind,
            name,
            index,
            requested,
            n=n,
            truth=0.0,
            estimate=float(flag),
            std_error=1.0,
            rejected=flag,
        )
        for name, flag in zip(names[: len(found)], found, strict=True)
    ]
    if kind == "history":
        rows += _error_rows(kind, pipeline, index, requested, n, sample)
    if len(rows) != len(names):
        raise RuntimeError(f"{kind} {pipeline} wrote {len(rows)} of its {len(names)} cells")
    return rows


# ---- the loop ----------------------------------------------------------------------------------


def _scaled(count: int, scale: float, budget: int | None) -> int:
    if budget is not None:
        return min(count, budget)
    return max(2, round(count * scale)) if scale < 1.0 else count


def payloads(stage: str = DECLARED, *, scale: float = 1.0, budget: int | None = None) -> list[Key]:
    """Every key of ``stage``, kind-major. A smoke passes ``scale < 1`` or a ``budget`` (a cap
    on every cell), and its keys draw from the ``smoke`` stream."""
    stream = stage if scale >= 1.0 and budget is None else SMOKE
    keys: list[Key] = []
    for (kind, pipeline), declared in study.counts_of(stage).items():
        count = _scaled(declared, scale, budget)
        keys += [(kind, pipeline, index, count, stream) for index in range(count)]
    return keys


def stage_payloads(stage: str, scale: float = 1.0) -> list[Key]:
    """Every key of the screen or the pilot (plan 5.4); ``scale < 1`` is its smoke."""
    if stage not in STAGE_LABELS:
        raise ValueError(f"{stage!r} is not the screen or the pilot")
    return payloads(stage, scale=scale)


def _fit_key(key: Key, drawn: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    kind, pipeline, index, requested, stream = key
    start = time.process_time()
    found = study.sample(stream, kind, pipeline, index)
    found["key_seconds"] = time.process_time() - start
    return key_rows(kind, pipeline, index, requested, found), found


def _cells_of(key: Key) -> list[str]:
    family = FAMILIES[key[0]]
    return [f"{family}/{cell}" for cell in study.cell_names(key[0], key[1])]


def _cell_of(key: Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: Key) -> int:
    return int(key[2])


def fit(
    keys: Sequence[Key],
    n_jobs: int,
    *,
    label: str = "properties",
    checkpoint: Path | Literal["ambient"] | None = "ambient",
) -> list[tuple[list[dict[str, Any]], dict[str, Any]]]:
    """Fit ``keys`` through the property loop; each surviving key's rows and readings."""
    if not keys:
        return []
    return fit_properties(
        keys,
        _fit_key,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        label=label,
        rows_at=0,
        checkpoint=checkpoint,
    )


#: One (kind, pipeline)'s readings, each with its key's ``index``.
Samples = Mapping[tuple[str, str], list[dict[str, Any]]]


def split(
    keys: Sequence[Key], values: Sequence[tuple[list[dict[str, Any]], dict[str, Any]]]
) -> tuple[pd.DataFrame, dict[tuple[str, str], list[dict[str, Any]]]]:
    """The rows and the readings of the fitted ``values``, matched to their keys by cell."""
    by_cell = {(_cell_of(key), _replicate_of(key)): key for key in keys}
    rows: list[dict[str, Any]] = []
    samples: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for found, reading in values:
        first = found[0]
        key = by_cell[(f"{first['property']}/{first['cell']}", int(first["replicate"]))]
        rows += found
        samples.setdefault((key[0], key[1]), []).append({"index": key[2], **reading})
    frame = pd.DataFrame(rows, columns=list(REPLICATE_COLUMNS))
    for found_samples in samples.values():
        found_samples.sort(key=lambda reading: reading["index"])
    return frame, samples


def _check_cells(rows: pd.DataFrame) -> None:
    for family, declared in study.PROPERTY_CELLS.items():
        found = set(rows.loc[rows["property"] == family, "cell"])
        if found != set(declared):
            raise RuntimeError(f"{family} cells {sorted(found ^ set(declared))} differ")


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, scale: float = 1.0
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Fit every declared key; return the rows and the printed readings (``printed.csv``).

    Parameters
    ----------
    n_jobs : int
        Worker processes.
    scale : float
        Share of every declared count to run, for a smoke on the ``smoke`` stream; 1 is the
        declared run, which refuses to start while the pilot's record is empty.

    Returns
    -------
    tuple
        The property rows and :data:`PRINTED_FILE`'s frame by file name.
    """
    record = study.require_pilot_record() if scale >= 1.0 else study.PILOT_RECORD
    keys = payloads(DECLARED, scale=scale)
    rows, samples = split(keys, fit(keys, n_jobs))
    _check_cells(rows)
    return rows, {PRINTED_FILE: printed_frame(rows, samples, record)}


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, scale: float = 1.0) -> pd.DataFrame:
    """The rows of :func:`generate_property_artifacts`."""
    return generate_property_artifacts(n_jobs=n_jobs, scale=scale)[0]


def shard_payloads(shard: tuple[int, int], budget: int | None = None) -> list[Key]:
    """Shard ``(index, total)`` of the declared run: the ``index``-th contiguous block of every
    cell's keys, so each shard carries its share of every cost.

    Raises
    ------
    ValueError
        When ``shard`` is not one of ``1/k`` to ``k/k``.
    """
    index, total = shard
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    return [
        key for key in payloads(DECLARED, budget=budget) if key[2] * total // key[3] == index - 1
    ]


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    """The ``(label, cell, replicate)`` of every property checkpoint of one shard, or the run."""
    keys = payloads(DECLARED, budget=budget) if shard is None else shard_payloads(shard, budget)
    return [("properties", _cell_of(key), _replicate_of(key)) for key in keys]


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    """Fit one shard's keys (:func:`shard_payloads`), for a split run.

    The declared shards (no ``budget``) refuse to start while the pilot's record is empty.
    """
    if budget is None:
        study.require_pilot_record()
    keys = shard_payloads(shard, budget)
    return split(keys, fit(keys, n_jobs))[0]


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every cell, with its role, its size and its declared count of keys."""
    counts: dict[str, int] = {}
    sizes: dict[str, int] = {}
    for kind, pipeline, *_ in payloads(DECLARED):
        for name in _cells_of((kind, pipeline, 0, 0, DECLARED)):
            counts[name] = counts.get(name, 0) + 1
            if kind == "direct":
                sizes[name] = int(pipeline.split("@")[1])
            elif kind == "history_small":
                sizes[name] = study.SMALL_N
            else:
                sizes[name] = laws.SIZES[laws.law_of(pipeline)]
    out = []
    for name, count in counts.items():
        family, cell = name.split("/", 1)
        out.append(
            PropertyCell(
                property=family,
                cell=cell,
                dgp=study.PRIMARY_SCENARIO,
                outcome_learner=lambda: None,
                treatment_learner=lambda: None,
                n=sizes[name],
                replicates=count,
                seed=study.SEED,
                role=role_of(family, cell),
                estimand="rejection_rate",
            )
        )
    return tuple(out)


# ---- counts, errors and labels -----------------------------------------------------------------


def _selected(rows: pd.DataFrame, kind: str, cell: str) -> pd.DataFrame:
    return rows.loc[(rows["property"] == FAMILIES[kind]) & (rows["cell"] == cell)]


def count(rows: pd.DataFrame, kind: str, cell: str) -> tuple[int, int]:
    """A cell's flagged count and its total."""
    selected = _selected(rows, kind, cell)
    return int(selected["rejected"].sum()), len(selected)


def _direct_name(pipeline: str) -> str:
    return f"{pipeline}@{laws.SIZES[laws.law_of(pipeline)]}"


def mean_error(rows: pd.DataFrame, pipeline: str, role: str) -> float:
    """A pipeline's mean ``||f_hat - f||`` over its direct simulation's draws (M2).

    P-ok-M's direct simulation is the primary phase (n3), which carries no nuisance error, so
    P-ok-M's figure averages its C-M1 fits instead.
    """
    if pipeline == "P-ok-M":
        selected = _selected(rows, "history", f"P-ok-M__error[{role}]")
    else:
        selected = _selected(rows, "direct", f"{pipeline}__error[{role}]")
    return float(selected["estimate"].mean()) if len(selected) else math.nan


def mean_calibration(rows: pd.DataFrame, pipeline: str, role: str) -> float:
    """A pipeline's mean calibration slope of the truth on ``f_hat``, read as :func:`mean_error`."""
    kind = "history" if pipeline == "P-ok-M" else "direct"
    selected = _selected(rows, kind, f"{pipeline}__calslope[{role}]")
    return float(selected["estimate"].mean()) if len(selected) else math.nan


def labels(rows: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """M2's label of each adaptive pipeline, with both mean errors."""
    out = {}
    for adaptive, (correct, role) in laws.M2_COMPARISONS.items():
        adaptive_error = mean_error(rows, adaptive, role)
        correct_error = mean_error(rows, correct, role)
        out[adaptive] = {
            "role": role,
            "error": adaptive_error,
            "correct": correct,
            "correct_error": correct_error,
            "valid_adaptive": rules.valid_adaptive(adaptive_error, correct_error),
        }
    return out


#: Each detection gate's failing pipeline, its adaptive comparison and its correct one.
DETECTIONS: Mapping[str, tuple[str, str, str]] = {
    "G2": ("P-hdrop", "P-hSL", "P-ok-M"),
    "G6": ("P-gdrop-CS", "P-gSL-CS", "P-ok-CS"),
    "G10": ("P-gdrop-L1", "P-gSL-L1", "P-ok-L1"),
}
#: Each guard's pipeline and the record field of its cap.
GUARDS: Mapping[str, tuple[str, str]] = {
    "G3a": ("P-hSL", "c1"),
    "G7a": ("P-gSL-CS", "c2"),
    "G11a": ("P-gSL-L1", "c3"),
}
#: Each level gate's oracle.
LEVELS: Mapping[str, str] = {"G1": "oracle-M", "G5": "oracle-CS", "G8": "oracle-L1"}
#: Each control's reduced pipeline and the detection gate it must fail.
CONTROLS: Mapping[str, tuple[str, str]] = {
    "K1": ("P-hdrop", "G2"),
    "K2": ("P-hdrop", "G2"),
    "K3": ("P-gdrop-CS", "G6"),
    "K4": ("P-gdrop-CS", "G6"),
    "K5": ("P-gdrop-L1", "G10"),
    "K5'": ("P-gdrop-L1", "G10"),
    "K6": ("P-gdrop-L1", "G10"),
}


def comparisons(rows: pd.DataFrame) -> dict[str, str]:
    """Each detection gate's comparison pipeline by M2's rule on the rows' labels."""
    found = labels(rows)
    return {
        gate: rules.comparison(adaptive, correct, bool(found[adaptive]["valid_adaptive"]))
        for gate, (_, adaptive, correct) in DETECTIONS.items()
    }


def k5_gated(record: PilotRecord | None) -> str:
    """The control G10's own-input check gates: K5, or K5' when the pilot replaced it."""
    return "K5'" if record is not None and record.k5_replaced else "K5"


def g9_entry(rows: pd.DataFrame) -> dict[str, Any]:
    """G9's entry, read from the screened candidate's direct rows before any C-S3 row."""
    chosen = study.chosen_candidate()
    if chosen is None:
        return {"candidate": None, "confirmed": False, "bound": math.nan}
    selected = _selected(rows, "direct", f"{chosen}__n{laws.CS_N}")
    confirmed, bound = rules.g9_entry(selected["estimate"], selected["std_error"])
    return {
        "candidate": chosen,
        "confirmed": confirmed,
        "bound": bound,
        "draws": len(selected),
        "se_ratio": rules.se_ratio(selected["estimate"], selected["std_error"]),
    }


def rule_cells(record: PilotRecord | None) -> dict[str, tuple[str, str]]:
    """The cell each rule's verdict is written on, ``rule -> (family, cell)``."""
    written: dict[str, tuple[str, str]] = {
        **{gate: ("oracle", f"{oracle}__target") for gate, oracle in LEVELS.items()},
        **{
            gate: ("history", f"{failing}__history") for gate, (failing, _, _) in DETECTIONS.items()
        },
        **{gate: ("history", f"{pipeline}__family") for gate, (pipeline, _) in GUARDS.items()},
        **{name: ("history", f"{pipeline}__{name}") for name, (pipeline, _) in CONTROLS.items()},
        "G4": ("ladder", "P-ins-M__upward"),
        "G4'": ("ladder", "P-ins-M__scaled"),
    }
    chosen = study.chosen_candidate()
    if chosen is not None:
        written["G9"] = ("ladder", f"{chosen}__upward")
        written["G9'"] = ("ladder", f"{chosen}__scaled")
    return {rule: (FAMILIES[kind], cell) for rule, (kind, cell) in written.items()}


def gated(rule: str, record: PilotRecord | None) -> bool:
    """Whether ``rule`` is gated before the rows are read: a guard by its pilot cap, G4 and G9 by
    the pilot's pass probability, the K5 pair by the pilot's response; a run without a record (a
    smoke) gates none of these. G9 also needs its entry, which :func:`verdicts` reads."""
    if rule in GUARDS:
        return record is not None and getattr(record, GUARDS[rule][1]) is not None
    if rule == "G4":
        return record is not None and rules.ladder_gated(record.g4)
    if rule == "G9":
        return record is not None and rules.ladder_gated(record.g9)
    if rule in ("K5", "K5'"):
        return rule == k5_gated(record)
    return True


def role_of(family: str, cell: str) -> str:
    """A cell's role: ``positive`` where a gated rule writes its verdict, diagnostic elsewhere."""
    record = study.PILOT_RECORD
    for rule, written in rule_cells(record).items():
        if written == (family, cell) and gated(rule, record):
            return "positive"
    return DIAGNOSTIC_ROLE


def _all_scaled(rows: pd.DataFrame, pipelines: Sequence[str]) -> bool:
    found = [count(rows, "ladder", f"{p}__scaled") for p in pipelines]
    return all(total > 0 for _, total in found) and not any(x for x, _ in found)


def verdicts(rows: pd.DataFrame, record: PilotRecord | None) -> dict[str, dict[str, Any]]:
    """Each declared rule's verdict (plan 5.3): gated rules and gated-to-fail controls."""
    compare = comparisons(rows)
    shown: dict[str, dict[str, Any]] = {}
    for gate, oracle in LEVELS.items():
        x, n = count(rows, "oracle", f"{oracle}__target")
        shown[gate] = {"passed": rules.level(x), "counts": {oracle: (x, n)}}
    for gate, (failing, _, _) in DETECTIONS.items():
        valid = count(rows, "history", f"{compare[gate]}__history")
        fail = count(rows, "history", f"{failing}__history")
        shown[gate] = {
            "passed": rules.separation(*valid, *fail),
            "comparison": compare[gate],
            "counts": {compare[gate]: valid, failing: fail},
        }
    for name, (pipeline, gate) in CONTROLS.items():
        valid = count(rows, "history", f"{compare[gate]}__history")
        control = count(rows, "history", f"{pipeline}__{name}")
        shown[name] = {
            "passed": not rules.separation(*valid, *control),
            "counts": {compare[gate]: valid, name: control},
        }
    for gate, (pipeline, field) in GUARDS.items():
        cap = None if record is None else getattr(record, field)
        x, n = count(rows, "history", f"{pipeline}__family")
        shown[gate] = {
            "passed": None if cap is None else bool(x <= cap),
            "cap": cap,
            "counts": {pipeline: (x, n)},
        }
    valid = count(rows, "ladder", "P-ok-M__upward")
    short = count(rows, "ladder", "P-ins-M__upward")
    shown["G4"] = {
        "passed": rules.ladder_separation(*valid, *short),
        "counts": {"P-ok-M": valid, "P-ins-M": short},
    }
    shown["G4'"] = {"passed": _all_scaled(rows, ("P-ok-M", "P-ins-M", "P-bSL")), "counts": {}}
    chosen = study.chosen_candidate()
    entry = g9_entry(rows)
    if chosen is not None:
        valid = count(rows, "ladder", "P-ok-CS__upward")
        short = count(rows, "ladder", f"{chosen}__upward")
        shown["G9"] = {
            "passed": rules.ladder_separation(*valid, *short),
            "counts": {"P-ok-CS": valid, chosen: short},
            "entry": entry,
        }
        shown["G9'"] = {"passed": _all_scaled(rows, ("P-ok-CS", chosen)), "counts": {}}
    for name, verdict in shown.items():
        verdict["gated"] = gated(name, record) and (name != "G9" or bool(entry["confirmed"]))
    return shown


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: the gated rules on their cells, recorded readings elsewhere."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    summary["passed"] = True
    record = study.PILOT_RECORD
    shown = verdicts(rows, record)
    for rule, (family, cell) in rule_cells(record).items():
        where = (summary["property"] == family) & (summary["cell"] == cell)
        if shown[rule]["gated"]:
            summary.loc[where, "passed"] = bool(shown[rule]["passed"])
        else:
            # A rule gated off after the rows were built (G9 without its entry) never judged
            # its cell, which must not stand as a passed positive.
            summary.loc[where & (summary["role"] == "positive"), "role"] = DIAGNOSTIC_ROLE
    return finish(summary, rates)


# ---- the printed readings ----------------------------------------------------------------------


def _rate(found: tuple[int, int]) -> dict[str, float]:
    x, n = found
    if n == 0:
        return {"count": 0, "total": 0}
    interval = rejection_interval(x, n)
    return {
        "count": x,
        "total": n,
        "rate": interval.estimate,
        "lower": interval.lower,
        "upper": interval.upper,
    }


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    found = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if not found.size:
        return {}
    return {f"q{int(q * 100)}": float(np.quantile(found, q)) for q in (0.1, 0.5, 0.9)}


def direct_status(draws: Sequence[Mapping[str, Any]], truth: float | None) -> dict[str, float]:
    """A direct simulation's mean, SE ratio and, against ``truth``, bias and coverage."""
    if not draws:
        return {}
    psi = np.array([d["psi"] for d in draws])
    se = np.array([d["se"] for d in draws])
    found = {
        "draws": float(psi.size),
        "mean": float(psi.mean()),
        "se_ratio": rules.se_ratio(psi, se),
    }
    if truth is not None:
        found["bias"] = float(psi.mean() - truth)
        found["coverage"] = float(np.mean(np.abs(psi - truth) <= _Z * se))
    return found


def _mean_errors(found: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    roles = found[0].get("errors", {}) if found else {}
    return {
        role: {
            "l2": float(np.mean([r["errors"][role]["l2"] for r in found])),
            "slope": float(np.nanmean([r["errors"][role]["slope"] for r in found])),
        }
        for role in roles
    }


def _ratios(found: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    names = found[0]["history"]["ratio"] if found else {}
    return {
        name: _quantiles([r["history"]["ratio"].get(name, np.nan) for r in found]) for name in names
    }


def _slope_rate(found: Sequence[Mapping[str, Any]], name: str) -> dict[str, float]:
    return _rate((sum(name in r["calibration"]["flagged"] for r in found), len(found)))


def _ladder(found: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "upward": _rate((sum(_upward(r.get("rung")) for r in found), len(found))),
        "downward": _rate((sum(_downward(r.get("rung")) for r in found), len(found))),
        "log_rho": _quantiles([math.log(r["rho"]) for r in found if r["rho"] > 0]),
        "failed_refits": float(sum(r["rung"].get("failed", 0.0) for r in found)),
    }


def _drift(found: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "delta": {
            share: _quantiles([r["values"].get(f"delta_{share}", np.nan) for r in found])
            for share in ("0.5", "0.25")
        },
        "beyond_tau": float(
            np.mean([abs(r["values"].get("delta_0.5", 0.0)) > DRIFT_TAU for r in found])
        )
        if found
        else None,
        "flagged": _rate((sum(bool(r["flagged"]) for r in found), len(found))),
        "detail": sorted({line for r in found[:1] for line in r["detail"]}),
    }


def printed(rows: pd.DataFrame, samples: Samples) -> dict[str, Any]:
    """Every "Printed:" reading of plan 5.3, by its column (:data:`PRINTED`)."""

    def got(kind: str, pipeline: str) -> list[dict[str, Any]]:
        return list(samples.get((kind, pipeline), []))

    def direct(name: str) -> list[dict[str, Any]]:
        return got("direct", _direct_name(name))

    oracle_m = got("oracle", "oracle-M")
    ok_m = got("history", "P-ok-M")
    slopes = ok_m[0]["calibration"]["slopes"] if ok_m else {}
    pseudo = [name for name in slopes if name.startswith("pseudo")]
    out: dict[str, Any] = {
        "c_m1_slope_rate_hdrop": _slope_rate(got("history", "P-hdrop"), "mediated_treatment"),
        "c_m1_ratio": {
            **{p: _ratios(got("history", p)) for p in study.HISTORY["C-M1"]},
            "oracle-M": _ratios(oracle_m),
        },
        "c_m1_h_error": {
            p: _mean_errors(got("history", p)) for p in ("P-ok-M", "P-hSL", "P-hdrop")
        },
        "c_m1_pseudo": {
            name: {
                **_slope_rate(ok_m, name),
                "mean_se": float(np.mean([r["calibration"]["ses"][name] for r in ok_m])),
                "slope_sd": float(np.std([r["calibration"]["slopes"][name] for r in ok_m], ddof=1))
                if len(ok_m) > 1
                else math.nan,
            }
            for name in pseudo
        },
        "c_m1_ok_count": _rate(count(rows, "history", "P-ok-M__family")),
        "c_m1_oracle_family": {
            **_rate(count(rows, "oracle", "oracle-M__family")),
            "exact": rules.family_rate(4, int(oracle_m[0]["history"]["draws"]))
            if oracle_m
            else None,
        },
        "c_m1_hdrop_n1000": _rate(
            count(rows, "history_small", f"P-hdrop__history_n{study.SMALL_N}")
        ),
    }
    out.update(
        {
            "c_m2_rates": {p: _ladder(got("ladder", p)) for p in ("P-ok-M", "P-ins-M", "P-bSL")},
            "c_m2_se_ratio": {
                "P-ok-M (C-M1's fits)": direct_status(ok_m, laws.truth("P-ok-M")).get("se_ratio"),
                **{
                    p: direct_status(direct(p), laws.truth(p)).get("se_ratio")
                    for p in ("P-ins-M", "P-bSL")
                },
            },
            "c_m2_bsl": {
                "ladder": _ladder(got("ladder", "P-bSL")),
                "direct": direct_status(direct("P-bSL"), laws.truth("P-bSL")),
                "b_error": _mean_errors(direct("P-bSL")),
            },
            "c_m3_drift": {p: _drift(got("drift", p)) for p in ("P-ok-M", "P-bslow")},
        }
    )
    chosen = study.chosen_candidate()
    out.update(
        {
            "c_s1_slope_rate_gdrop": _slope_rate(got("history", "P-gdrop-CS"), "propensity"),
            "c_s1_ratio": {
                **{p: _ratios(got("history", p)) for p in study.HISTORY["C-S1"]},
                "oracle-CS": _ratios(got("oracle", "oracle-CS")),
            },
            "c_s1_errors": {p: _mean_errors(got("history", p)) for p in study.HISTORY["C-S1"]},
            "c_s1_ok_count": _rate(count(rows, "history", "P-ok-CS__family")),
            "c_s1_x131": "X131 Part A has not merged, so no hazard-calibration reading is printed",
            "c_s2_drift": _drift(got("drift", "P-ok-CS")),
            "c_s3_ok_rates": _ladder(got("ladder", "P-ok-CS")),
            "c_s3_se_rates": _ladder(got("ladder", chosen)) if chosen else "no candidate screened",
            "c_s3_se_ratio": {
                p: direct_status(direct(p), laws.truth(p)).get("se_ratio")
                for p in ("P-ok-CS", *((chosen,) if chosen else ()))
            },
            "c_s3_g9_entry": g9_entry(rows),
        }
    )
    out.update(
        {
            "c_p1_slope_rate_gdrop": _slope_rate(got("history", "P-gdrop-L1"), "propensity"),
            "c_p1_errors": {p: _mean_errors(got("history", p)) for p in study.HISTORY["C-P1"]},
            "c_p1_ok_count": _rate(count(rows, "history", "P-ok-L1__family")),
            "c_p1_k5": {
                name: _rate(count(rows, "history", f"P-gdrop-L1__{name}")) for name in ("K5", "K5'")
            },
            "status": {
                name: {
                    **direct_status(got("direct", pipeline), laws.truth(name)),
                    "errors": _mean_errors(got("direct", pipeline)),
                }
                for kind, pipeline in study.counts_of(DECLARED)
                if kind == "direct"
                for name in [pipeline.split("@")[0]]
            },
            "labels": labels(rows),
        }
    )
    return out


#: Each "Printed:" item of plan 5.3 and its column in ``printed.csv``.
PRINTED: Mapping[str, str] = {
    "C-M1: the slope's flag rate at h on P-hdrop": "c_m1_slope_rate_hdrop",
    "C-M1: per-model S / S*": "c_m1_ratio",
    "C-M1: P-hSL's and P-ok-M's ||h_hat - h|| and calibration against the true h": "c_m1_h_error",
    "C-M1: the static pseudo-regression slopes' rates and SE against spread on P-ok-M (m6)": (
        "c_m1_pseudo"
    ),
    "C-M1: G3, P-ok-M's count": "c_m1_ok_count",
    "C-M1: the oracle's family count against the exact family rate": "c_m1_oracle_family",
    "C-M1: P-hdrop's detection at n = 1000 (the n = 1000 line)": "c_m1_hdrop_n1000",
    "C-M2: rates in both directions and log rho": "c_m2_rates",
    "C-M2: each pipeline's direct-simulation SE ratio": "c_m2_se_ratio",
    "C-M2: P-bSL's ladder with its direct simulation and ||b_hat - b||": "c_m2_bsl",
    "C-M3: drift on P-ok-M and P-bslow": "c_m3_drift",
    "C-S1: the slope's rate on P-gdrop-CS": "c_s1_slope_rate_gdrop",
    "C-S1: S / S*": "c_s1_ratio",
    "C-S1: propensity errors": "c_s1_errors",
    "C-S1: G7, P-ok-CS's count": "c_s1_ok_count",
    "C-S1: X131's readings on P-ok-CS": "c_s1_x131",
    "C-S2: drift on P-ok-CS with the selections' lines": "c_s2_drift",
    "C-S3: P-ok-CS's rates at each direction and log rho": "c_s3_ok_rates",
    "C-S3: P-se-CS's rates at each direction and log rho": "c_s3_se_rates",
    "C-S3: the direct-simulation SE ratio": "c_s3_se_ratio",
    "C-S3: G9's entry, read before any C-S3 row": "c_s3_g9_entry",
    "C-P1: the slope's rate on P-gdrop-L1": "c_p1_slope_rate_gdrop",
    "C-P1: propensity errors": "c_p1_errors",
    "C-P1: P-ok-L1's count": "c_p1_ok_count",
    "C-P1: K5 and K5' (the pilot's declared response)": "c_p1_k5",
    "Each pipeline's status with its nuisance errors": "status",
    "M2's labels": "labels",
}


def _family(record: PilotRecord) -> dict[str, Any]:
    probabilities = rules.family_probabilities(
        record.separations,
        guards={gate: getattr(record, field) is not None for gate, (_, field) in GUARDS.items()},
        ladders={"G4": record.g4, "G9": record.g9},
    )
    return {"items": probabilities, "product": rules.family_product(probabilities)}


def printed_frame(rows: pd.DataFrame, samples: Samples, record: PilotRecord | None) -> pd.DataFrame:
    """``printed.csv``: each printed reading, the rules' verdicts and the family table, one JSON
    value per row."""
    readings = printed(rows, samples)
    entries = [(item, column, readings[column]) for item, column in PRINTED.items()]
    if record is not None:
        entries.append(("The family table (plan 5.3)", "family", _family(record)))
    entries += [
        ("Each pipeline's description", "pipelines", dict(laws.LABELS)),
        ("Each rule's verdict and counts", "rules", verdicts(rows, record)),
    ]
    return pd.DataFrame(
        [
            {
                "column": column,
                "item": item,
                "value": json.dumps(value, sort_keys=True, default=str),
            }
            for item, column, value in entries
        ],
        columns=["column", "item", "value"],
    )


# ---- the screen and the pilot ------------------------------------------------------------------


def _measured(samples: Samples) -> dict[tuple[str, str], float]:
    return {
        key: float(np.median([reading["key_seconds"] for reading in found]))
        for key, found in samples.items()
        if found
    }


def screen_verdicts(rows: pd.DataFrame, samples: Samples) -> dict[str, Any]:
    """The screen's figures (plan 5.4): each candidate's SE ratio at ``R = 200`` and the
    candidate the declared rule picks."""
    ratios = {}
    status = {}
    for name in laws.SE_CANDIDATES:
        found = samples.get(("direct", _direct_name(name)), [])
        status[name] = direct_status(found, laws.truth(name))
        ratios[name] = float(status[name].get("se_ratio", math.nan))
    record = ScreenRecord(ratios=ratios, chosen=rules.se_candidate(ratios))
    measured = _measured(samples)
    return {
        "record": record,
        "status": status,
        "seconds_per_key": {f"{k} {p}": v for (k, p), v in measured.items()},
        "screen_cpu_hours": study.budget(SCREEN, measured=measured),
    }


def pilot_verdicts(rows: pd.DataFrame, samples: Samples) -> dict[str, Any]:
    """The pilot's stop rules, the figures the record takes (plan 5.4), the measured seconds per
    key and the pilot's and the declared run's CPU-hours at those seconds."""
    compare = comparisons(rows)
    pilot_counts = {
        "P-hdrop": count(rows, "history", "P-hdrop__history")[0],
        "P-gdrop-CS": count(rows, "history", "P-gdrop-CS__history")[0],
        "P-gdrop-L1": count(rows, "history", "P-gdrop-L1__history")[0],
        **{oracle: count(rows, "oracle", f"{oracle}__target")[0] for oracle in study.ORACLES},
        **{
            name: count(rows, "history", f"{pipeline}__{name}")[0]
            for name, (pipeline, _) in CONTROLS.items()
        },
    }
    stops, replaced = rules.pilot_stops(pilot_counts)
    separations = {
        gate: (
            count(rows, "history", f"{failing}__history"),
            count(rows, "history", f"{compare[gate]}__history"),
        )
        for gate, (failing, _, _) in DETECTIONS.items()
    }
    g4 = rules.jeffreys_pass_probability(
        count(rows, "ladder", "P-ins-M__upward"), count(rows, "ladder", "P-ok-M__upward")
    )
    chosen = study.chosen_candidate()
    g9 = (
        rules.jeffreys_pass_probability(
            count(rows, "ladder", f"{chosen}__upward"), count(rows, "ladder", "P-ok-CS__upward")
        )
        if chosen is not None
        else None
    )
    caps = {
        field: rules.adaptive_cap(*count(rows, "history", f"{pipeline}__family"))
        for pipeline, field in GUARDS.values()
    }
    record = PilotRecord(
        c1=caps["c1"],
        c2=caps["c2"],
        c3=caps["c3"],
        g4=g4,
        g9=g9,
        k5_replaced=replaced,
        separations=separations,
        labels={name: bool(found["valid_adaptive"]) for name, found in labels(rows).items()},
    )
    family = _family(record)
    if family["product"] < rules.FAMILY_FLOOR:
        stops.append(
            f"the family product is {family['product']:.3f} below {rules.FAMILY_FLOOR} "
            "(plan 5.3, the rule)"
        )
    direct = {
        name: {
            **direct_status(samples.get(("direct", _direct_name(name)), []), laws.truth(name)),
            "errors": _mean_errors(samples.get(("direct", _direct_name(name)), [])),
        }
        for name in study.PILOT_DIRECT
    }
    ok_m = list(samples.get(("history", "P-ok-M"), []))
    pseudo = printed(rows, samples)["c_m1_pseudo"] if ok_m else {}
    measured = _measured(samples)
    return {
        "stops": stops,
        "record": record,
        "family": family,
        "counts": pilot_counts,
        "comparisons": compare,
        "labels": labels(rows),
        "direct": direct,
        "pseudo_slopes": pseudo,
        "seconds_per_key": {f"{k} {p}": v for (k, p), v in measured.items()},
        "pilot_cpu_hours": study.budget(PILOT, measured=measured),
        "declared_cpu_hours": study.budget(DECLARED, measured=measured),
    }


# ---- the declared rules of the failure accounting ----------------------------------------------


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(*cells_read: tuple[str, str]) -> pf.Reads:
    return lambda ctx, row: list(cells_read)


#: The cells each rule reads beyond its own (the comparisons M2 may pick, and the error rows).
def _rule_reads(rule: str) -> list[tuple[str, str]]:
    history = FAMILIES["history"]
    if rule in DETECTIONS:
        _, adaptive, correct = DETECTIONS[rule]
        return [
            (history, f"{adaptive}__history"),
            (history, f"{correct}__history"),
        ]
    if rule in CONTROLS:
        return _rule_reads(CONTROLS[rule][1])
    if rule == "G4":
        return [(FAMILIES["ladder"], "P-ok-M__upward")]
    if rule == "G9":
        chosen = study.chosen_candidate()
        return [
            (FAMILIES["ladder"], "P-ok-CS__upward"),
            (FAMILIES["direct"], f"{chosen}__n{laws.CS_N}"),
        ]
    return []


def _rules() -> tuple[pf.FamilyRule, ...]:
    # Not accountable: each gated row reads a rule across cells (a binomial count against a
    # declared range or cap, a pair of Clopper-Pearson intervals, an exact identity), and a lost
    # data set has no candidate value the study can defend, so a row whose cells lost one is red
    # at any bound. ``FAILURE_BOUND`` is 0 in any case.
    by_family: dict[str, list[Any]] = {}
    record = study.PILOT_RECORD
    for rule, (family, cell) in rule_cells(record).items():
        read = [item for item in _rule_reads(rule) if item != (family, cell)]
        read.append((family, cell))
        by_family.setdefault(family, []).append(
            pf.unaccountable_clause(
                f"{rule} on {cell}",
                statistic="a binomial count, a pair of Clopper-Pearson intervals or an identity",
                read=_verdict_read,
                applies=pf.cells(cell),
                reads=_reads(*read),
            )
        )
    return tuple(
        pf.FamilyRule(
            families=frozenset({family}), shared="summarize_properties", clauses=tuple(clauses)
        )
        for family, clauses in by_family.items()
    )


#: The failure accounting's declared rules.
PROPERTY_RULES = _rules()


__all__ = [
    "CONTROLS",
    "DETECTIONS",
    "FAILURE_BOUND",
    "GUARDS",
    "LEVELS",
    "PRINTED",
    "PRINTED_FILE",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "STAGE_LABELS",
    "comparisons",
    "count",
    "declared_cells",
    "direct_status",
    "fit",
    "flags",
    "g9_entry",
    "generate_property_artifacts",
    "generate_property_rows",
    "generate_shard_rows",
    "key_rows",
    "labels",
    "mean_error",
    "payloads",
    "pilot_verdicts",
    "printed",
    "printed_frame",
    "role_of",
    "rule_cells",
    "screen_verdicts",
    "shard_checkpoints",
    "shard_payloads",
    "split",
    "stage_payloads",
    "summarize_properties",
    "verdicts",
]
