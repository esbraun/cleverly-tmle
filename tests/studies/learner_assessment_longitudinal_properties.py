"""The property families of the X130 Part C study (``learner-assessment-longitudinal``).

One family per kind of key (:data:`~tests.studies.learner_assessment_longitudinal.FAMILIES`),
each read in :func:`summarize_properties` by the declared rules of
:mod:`tests.studies._learner_assessment_longitudinal_rules` (X130 plan-C rev C4, section 5.3).
A row's ``rejected`` is the tool's flag on that data set (the history test, a slope, a coverage
or balance check, an upward ladder rejection, a control's mutated reading); a direct
simulation's row holds the estimate, its SE and the truth.

A key is ``(kind, pipeline, index, requested, stream)``; a direct simulation's ``pipeline`` is
``"<pipeline>@<n>"`` and its ``index`` a draw. Each key draws its own data set from
:func:`~tests.studies.learner_assessment_longitudinal.data_seed`, so a key's value is a function
of the key alone: the run checkpoints every key, resumes from the checkpoints, and splits into
shards without changing a row. A key's value is its rows and its full readings; the readings
feed the printed columns (``printed.csv``) and the pilot's verdicts.

The pilot (plan 5.4) runs on this loop with the pilot's counts on stream ``pilot``
(:func:`pilot_payloads`, :func:`pilot_verdicts`). The declared run refuses to start while
:data:`~tests.studies.learner_assessment_longitudinal.PILOT_RECORD` is empty.
"""

from __future__ import annotations

import functools
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from cleverly.validation._learner_assessment import DRIFT_TAU
from tests.parallel import STUDY_JOBS
from tests.studies import _learner_assessment_longitudinal_cells as cells
from tests.studies import _learner_assessment_longitudinal_laws as laws
from tests.studies import _learner_assessment_longitudinal_rules as rules
from tests.studies import _learner_assessment_longitudinal_witnesses as witnesses
from tests.studies import learner_assessment_longitudinal as study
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
from tests.studies.learner_assessment_longitudinal import (
    DECLARED,
    FAMILIES,
    ORACLE,
    PILOT,
    SMOKE,
    STUDY,
    N,
    PilotRecord,
)

#: A lost fit is not expected on any family; the accounting reads any loss as a red cell.
FAILURE_BOUND = 0.0
#: The draw-level statistic the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
#: The published file of the printed readings.
PRINTED_FILE = "printed.csv"
#: The checkpoint label of the pilot's loop, apart from the declared run's ``properties``.
PILOT_LABEL = "properties/pilot"
_Z = 1.959963984540054

Key = tuple[str, str, int, int, str]


# ---- one key's rows ----------------------------------------------------------------------------


@functools.cache
def ipsi_truth() -> dict[str, float]:
    """The declared IPSI truth (stream ``ipsi_truth``), computed once per process."""
    return laws.ipsi_truth(study.seed_of("ipsi_truth", "truth"))


def _truth(name: str) -> float:
    if laws.PIPELINES[name].method == "ipsi":
        return float(ipsi_truth()["contrast"])
    return laws.lc_truth(name)


def _upward(rung: Mapping[str, Any] | None) -> bool:
    rung = rung or {}
    return bool(rung.get("rho", 0.0) > 1.0 and rung.get("pvalue", 1.0) < rules.LEVEL)


def _downward(rung: Mapping[str, Any] | None) -> bool:
    rung = rung or {}
    return bool(rung.get("rho", 1.0) < 1.0 and rung.get("pvalue", 1.0) < rules.LEVEL)


def flags(kind: str, pipeline: str, sample: Mapping[str, Any]) -> list[bool]:
    """The flag each cell of :func:`~tests.studies.learner_assessment_longitudinal.cell_names`
    reads on one key's readings, in that order (a direct simulation's has none)."""
    if kind == "history":
        found = [sample["history"]["flagged"], sample["calibration"]["regression_flagged"]]
        if pipeline == "P-gdrop":
            found += [sample["K1"]["flagged"], sample["K2"]["flagged"]]
        return [bool(flag) for flag in found]
    if kind in ("history_oracle", "coverage_oracle"):
        return [bool(sample["node_rejected"]), bool(sample["family_rejected"])]
    if kind == "balance_oracle":
        return [bool(sample["flagged"]), bool(sample["right_at_a_flagged"])]
    if kind == "slope":
        found = [bool(sample["calibration"]["regression_flagged"])]
        if pipeline == "P-overfit":
            found.append(bool(cells.k3_flagged(sample, sample["k3"])))
        return found
    if kind == "density":
        found = [bool(sample["flagged"]), bool(sample["balance_flagged"])]
        return found + ([bool(sample["K4"])] if pipeline == "P-ddrop" else [])
    if kind == "balance":
        return [bool(sample["flagged"])] + ([bool(sample["K5"])] if pipeline == "P-rdrop" else [])
    if kind == "ladder":
        exact = math.isclose(sample["scaled_rho"], sample["rho"] / cells.SE_SCALE, rel_tol=1e-9)
        return [_upward(sample.get("rung")), _downward(sample.get("rung")), not exact]
    if kind == "drift":
        return [bool(sample["flagged"])]
    if kind == "witness":
        return [bool(sample.get("rejected", sample.get("flagged", False)))]
    raise ValueError(f"{kind} has no flags")


def _row(kind: str, cell: str, index: int, requested: int, **values: Any) -> dict[str, Any]:
    rejected = bool(values.pop("rejected"))
    return {
        "property": FAMILIES[kind],
        "cell": cell,
        "role": role_of(FAMILIES[kind], cell),
        "replicate": index,
        "n": values.pop("n", N),
        "requested_replicates": requested,
        "failed_replicates": 0,
        "covered": int(not rejected),
        "rejected": int(rejected),
        **values,
    }


def key_rows(
    kind: str, pipeline: str, index: int, requested: int, sample: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The property rows of one key's readings, one per cell it writes."""
    names = study.cell_names(kind, pipeline)
    if kind == "direct":
        name, size = pipeline.split("@")
        truth = _truth(name)
        psi, se = float(sample["psi"]), float(sample["se"])
        return [
            _row(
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
        ]
    return [
        _row(
            kind,
            name,
            index,
            requested,
            truth=0.0,
            estimate=float(flag),
            std_error=1.0,
            rejected=flag,
        )
        for name, flag in zip(names, flags(kind, pipeline, sample), strict=True)
    ]


# ---- the loop ----------------------------------------------------------------------------------


def _scaled(count: int, scale: float, budget: int | None) -> int:
    if budget is not None:
        return min(count, budget)
    return max(2, round(count * scale)) if scale < 1.0 else count


def payloads(stage: str = DECLARED, *, scale: float = 1.0, budget: int | None = None) -> list[Key]:
    """Every key of ``stage``, kind-major. A smoke passes ``scale < 1`` or a ``budget`` (a cap
    on every cell), and its keys draw from the ``smoke`` stream, never a pilot or declared one.
    """
    stream = stage if scale >= 1.0 and budget is None else SMOKE
    keys: list[Key] = []
    for (kind, pipeline), declared in study.counts_of(stage).items():
        count = _scaled(declared, scale, budget)
        keys += [(kind, pipeline, index, count, stream) for index in range(count)]
    return keys


def pilot_payloads(scale: float = 1.0) -> list[Key]:
    """Every key of the pilot (plan 5.4); ``scale < 1`` is its smoke on the ``smoke`` stream."""
    return payloads(PILOT, scale=scale)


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
            sizes[name] = int(pipeline.split("@")[1]) if kind == "direct" else N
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


# ---- the rules ---------------------------------------------------------------------------------

#: Each count a rule reads: ``name -> (kind, cell)``.
COUNT_CELLS: Mapping[str, tuple[str, str]] = {
    **{
        f"{reading} {pipeline}": ("history", f"{pipeline}__{reading}")
        for pipeline in ("P-ok", "P-gSL", "P-gdrop")
        for reading in ("history", "slope")
    },
    "K1": ("history", "P-gdrop__K1"),
    "K2": ("history", "P-gdrop__K2"),
    "oracle history node": ("history_oracle", "oracle__node"),
    "oracle history family": ("history_oracle", "oracle__family"),
    **{
        f"slope {pipeline}": ("slope", f"{pipeline}__slope")
        for pipeline in ("P-ok-SL", "P-ok-SDR", "P-ok-SDR-SL", "P-overfit", "P-overfit-last")
    },
    "K3": ("slope", "P-overfit__K3"),
    "density P-dok": ("density", "P-dok__density"),
    "density P-ddrop": ("density", "P-ddrop__density"),
    "K4": ("density", "P-ddrop__K4"),
    "balance P-rok": ("balance", "P-rok__balance"),
    "balance P-rdrop": ("balance", "P-rdrop__balance"),
    "K5": ("balance", "P-rdrop__K5"),
    "oracle coverage node": ("coverage_oracle", "oracle__node"),
    "oracle coverage family": ("coverage_oracle", "oracle__family"),
    "oracle balance": ("balance_oracle", "oracle__balance"),
    "K6": ("balance_oracle", "oracle__K6"),
    **{f"ladder {pipeline}": ("ladder", f"{pipeline}__upward") for pipeline in study.LADDER},
    **{f"scaled {pipeline}": ("ladder", f"{pipeline}__scaled") for pipeline in study.LADDER},
}


def counts(rows: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """Each rule's count and total from the rows: ``name -> (count, total)``."""
    found = {}
    for name, (kind, cell) in COUNT_CELLS.items():
        selected = rows.loc[(rows["property"] == FAMILIES[kind]) & (rows["cell"] == cell)]
        found[name] = (int(selected["rejected"].sum()), len(selected))
    return found


#: The counts each rule reads, for its verdict's record.
RULE_COUNTS: Mapping[str, tuple[str, ...]] = {
    "G1": ("oracle history node",),
    "G2": ("history P-gSL", "history P-gdrop"),
    "G3a": ("history P-gSL",),
    "K1": ("history P-gSL", "K1"),
    "K2": ("history P-gSL", "K2"),
    "G4a": ("slope P-ok-SL",),
    "G4s": ("slope P-ok-SDR", "slope P-ok-SDR-SL"),
    "G5": ("slope P-ok-SL", "slope P-overfit"),
    "K3": ("slope P-ok-SL", "K3"),
    "G6": ("oracle coverage node",),
    "G7": ("density P-dok", "density P-ddrop"),
    "K4": ("density P-dok", "K4"),
    "G8": ("oracle balance",),
    "G9": ("balance P-rok", "balance P-rdrop"),
    "K5": ("balance P-rok", "K5"),
    "K6": ("K6",),
    "G10": ("ladder P-ok-SL", "ladder P-ins"),
    "G10'": ("scaled P-ok-SL", "scaled P-ins"),
}


def rule_cells(record: PilotRecord | None) -> dict[str, tuple[str, str]]:
    """The cell each rule's verdict is written on, ``rule -> (family, cell)``."""
    g4s = "P-ok-SDR" if record is None else record.g4s_pipeline
    written = {
        "G1": ("history_oracle", "oracle__node"),
        "G2": ("history", "P-gdrop__history"),
        "G3a": ("history", "P-gSL__history"),
        "K1": ("history", "P-gdrop__K1"),
        "K2": ("history", "P-gdrop__K2"),
        "G4a": ("slope", "P-ok-SL__slope"),
        "G4s": ("slope", f"{g4s}__slope"),
        "G5": ("slope", "P-overfit__slope"),
        "K3": ("slope", "P-overfit__K3"),
        "G6": ("coverage_oracle", "oracle__node"),
        "G7": ("density", "P-ddrop__density"),
        "K4": ("density", "P-ddrop__K4"),
        "G8": ("balance_oracle", "oracle__balance"),
        "G9": ("balance", "P-rdrop__balance"),
        "K5": ("balance", "P-rdrop__K5"),
        "K6": ("balance_oracle", "oracle__K6"),
        "G10": ("ladder", "P-ins__upward"),
        "G10'": ("ladder", "P-ins__scaled"),
    }
    return {rule: (FAMILIES[kind], cell) for rule, (kind, cell) in written.items()}


def gated(rule: str, record: PilotRecord | None) -> bool:
    """Whether ``rule`` is gated: G3a and G4a by a pilot cap, G10 by its pass probability; a
    run without a record (a smoke) gates neither."""
    if rule in ("G3a", "G4a"):
        return record is not None and (record.c3 if rule == "G3a" else record.c4) is not None
    if rule == "G10":
        return record is not None and rules.g10_gated(record.g10)
    return True


def role_of(family: str, cell: str) -> str:
    """A cell's role: ``positive`` where a gated rule writes its verdict, diagnostic elsewhere.

    The row builders and :func:`declared_cells` both read it, so the two cannot disagree.
    """
    record = study.PILOT_RECORD
    for rule, written in rule_cells(record).items():
        if written == (family, cell) and gated(rule, record):
            return "positive"
    return DIAGNOSTIC_ROLE


def verdicts(rows: pd.DataFrame, record: PilotRecord | None) -> dict[str, dict[str, Any]]:
    """Each declared rule's verdict (plan 5.3): gated rules and gated-to-fail controls."""
    c = counts(rows)

    def sep(valid: str, failing: str) -> bool:
        return rules.separation(*c[valid], *c[failing])

    g4s = "P-ok-SDR" if record is None else record.g4s_pipeline
    shown: dict[str, dict[str, Any]] = {
        "G1": {"passed": rules.node_level(c["oracle history node"][0])},
        "G2": {"passed": sep("history P-gSL", "history P-gdrop")},
        "K1": {"passed": not sep("history P-gSL", "K1")},
        "K2": {"passed": not sep("history P-gSL", "K2")},
        "G4s": {"passed": rules.family_cap(c[f"slope {g4s}"][0]), "pipeline": g4s},
        "G5": {"passed": sep("slope P-ok-SL", "slope P-overfit")},
        "K3": {"passed": not sep("slope P-ok-SL", "K3")},
        "G6": {"passed": rules.node_level(c["oracle coverage node"][0])},
        "G7": {"passed": sep("density P-dok", "density P-ddrop")},
        "K4": {"passed": not sep("density P-dok", "K4")},
        "G8": {"passed": rules.family_cap(c["oracle balance"][0])},
        "G9": {"passed": sep("balance P-rok", "balance P-rdrop")},
        "K5": {"passed": not sep("balance P-rok", "K5")},
        "K6": {"passed": rules.exceeds_cap(c["K6"][0])},
        "G10": {"passed": rules.ladder_separation(*c["ladder P-ok-SL"], *c["ladder P-ins"])},
        "G10'": {
            "passed": all(c[f"scaled {p}"][1] > 0 for p in ("P-ok-SL", "P-ins"))
            and not any(c[f"scaled {p}"][0] for p in ("P-ok-SL", "P-ins"))
        },
    }
    for name, cap, key in (
        ("G3a", None if record is None else record.c3, "history P-gSL"),
        ("G4a", None if record is None else record.c4, "slope P-ok-SL"),
    ):
        shown[name] = {"passed": None if cap is None else bool(c[key][0] <= cap), "cap": cap}
    for name, verdict in shown.items():
        verdict["gated"] = gated(name, record)
        verdict["counts"] = {key: c[key] for key in RULE_COUNTS[name]}
    return shown


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: the gated rules on their cells, recorded readings elsewhere."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    summary["passed"] = True
    record = study.PILOT_RECORD
    shown = verdicts(rows, record)
    for rule, (family, cell) in rule_cells(record).items():
        if shown[rule]["gated"]:
            where = (summary["property"] == family) & (summary["cell"] == cell)
            summary.loc[where, "passed"] = bool(shown[rule]["passed"])
    return finish(summary, rates)


# ---- the printed readings ----------------------------------------------------------------------


def _rate(count: tuple[int, int]) -> dict[str, float]:
    x, n = count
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
        "se_ratio": float(np.mean(se) / np.std(psi, ddof=1)) if psi.size > 1 else float("nan"),
    }
    if truth is not None:
        found["bias"] = float(psi.mean() - truth)
        found["coverage"] = float(np.mean(np.abs(psi - truth) <= _Z * se))
    return found


def _movement(detail: Sequence[str], share: str) -> dict[str, float]:
    line = next(
        (
            d
            for d in detail
            if d.startswith(f"RMS change of out-of-fold predictions at f = {share}")
        ),
        "",
    )
    body = line.split(":", 1)[1] if ":" in line else ""
    found = {}
    for part in body.rstrip(".").split(", "):
        match = re.match(r"\s*(.+) ([0-9.eE+-]+)$", part)
        if match:
            found[match.group(1)] = float(match.group(2))
    return found


def printed(
    rows: pd.DataFrame, samples: Samples, ipsi: Mapping[str, float] | None = None
) -> dict[str, Any]:
    """Every "Printed:" reading of plan 5.3, by its column (:data:`PRINTED`)."""
    c = counts(rows)
    history = {p: list(samples.get(("history", p), [])) for p in ("P-ok", "P-gSL", "P-gdrop")}
    oracle = list(samples.get(("history_oracle", ORACLE), []))

    def direct(name: str, n: int = N) -> list[dict[str, Any]]:
        return list(samples.get(("direct", f"{name}@{n}"), []))

    def truth(name: str) -> float | None:
        if laws.PIPELINES[name].method == "ipsi":
            return None if ipsi is None else float(ipsi["contrast"])
        return laws.lc_truth(name)

    out: dict[str, Any] = {
        "c1_ok_count": _rate(c["history P-ok"]),
        "c1_oracle_family": {
            **_rate(c["oracle history family"]),
            "exact": rules.family_rate(6, int(oracle[0]["draws"])) if oracle else None,
        },
        "c1_gdrop_slope_flag_rate": _rate(
            (
                sum(r["calibration"]["mechanism_flagged"] for r in history["P-gdrop"]),
                len(history["P-gdrop"]),
            )
        ),
        "c1_gsl_mechanism_slope_rate": _rate(
            (
                sum(r["calibration"]["mechanism_flagged"] for r in history["P-gSL"]),
                len(history["P-gSL"]),
            )
        ),
        "c1_ratio_quantiles": {
            **{
                p: {
                    node: _quantiles([r["history"]["ratio"].get(node, np.nan) for r in rs])
                    for node in (rs[0]["history"]["ratio"] if rs else {})
                }
                for p, rs in history.items()
            },
            ORACLE: {
                node: _quantiles([r["ratio"][node] for r in oracle])
                for node in (oracle[0]["ratio"] if oracle else {})
            },
        },
        "c1_ipsi_bias": {
            name: direct_status(direct(name), truth(name)) for name in ("P-ok-IPSI", "P-gdrop-IPSI")
        },
        "c1_pit_alternative_rates": {
            p: _rate(
                (
                    sum(
                        min(r["pit_alternative"].values(), default=1.0)
                        * max(len(r["pit_alternative"]), 1)
                        <= rules.LEVEL
                        for r in rs
                    ),
                    len(rs),
                )
            )
            for p, rs in history.items()
        },
    }
    slope_rows = {
        p: list(samples.get(("slope", p), []))
        for p in ("P-ok-SL", "P-ok-SDR", "P-ok-SDR-SL", "P-overfit", "P-overfit-last")
    }

    def per_node(rs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
        names = rs[0]["calibration"]["slopes"] if rs else {}
        return {
            name: {
                "mean_slope": float(np.mean([r["calibration"]["slopes"][name] for r in rs])),
                "slope_sd": float(np.std([r["calibration"]["slopes"][name] for r in rs], ddof=1))
                if len(rs) > 1
                else float("nan"),
                "mean_se": float(np.mean([r["calibration"]["ses"][name] for r in rs])),
            }
            for name in names
            if name.startswith("regression")
        }

    out.update(
        {
            "c2_ok_count": _rate(c["slope P-ok"]),
            "c2_sdr_sl_count": _rate(c["slope P-ok-SDR-SL"]),
            "c2_overfit_last_slopes": per_node(slope_rows["P-overfit-last"]),
            "c2_ok_sl_slopes": per_node(slope_rows["P-ok-SL"]),
            "c2_se_against_spread": {
                **{p: per_node(rs) for p, rs in slope_rows.items()},
                **{p: per_node(rs) for p, rs in history.items()},
            },
        }
    )
    density = {p: list(samples.get(("density", p), [])) for p in ("P-dok", "P-ddrop")}
    balance = {p: list(samples.get(("balance", p), [])) for p in ("P-rok", "P-rdrop")}
    tails: dict[str, list[float]] = {}
    for p, rs in [*balance.items(), ("P-dok", density["P-dok"])]:
        for r in rs:
            values = r.get("values") if p != "P-dok" else r.get("balance_values")
            for key, value in (values or {}).items():
                if "tail_index" in key:
                    tails.setdefault(f"{p} {key}", []).append(value)
    out.update(
        {
            "c3_valid_rates": {
                "P-dok density": _rate(c["density P-dok"]),
                "P-rok balance": _rate(c["balance P-rok"]),
                "P-dok balance": _rate(
                    (sum(r["balance_flagged"] for r in density["P-dok"]), len(density["P-dok"]))
                ),
            },
            "c3_hill_rates": {key: float(np.mean(np.asarray(v) < 2.5)) for key, v in tails.items()},
            "c3_local_tests": {
                p: [line for r in rs for line in r.get("detail", []) if "local" in line.lower()][
                    :20
                ]
                for p, rs in density.items()
            },
            "c3_oracle_family": _rate(c["oracle coverage family"]),
        }
    )
    ladder = {p: list(samples.get(("ladder", p), [])) for p in study.LADDER}
    out.update(
        {
            "c4_rates": {
                p: {
                    "upward": _rate((sum(_upward(r.get("rung")) for r in rs), len(rs))),
                    "downward": _rate((sum(_downward(r.get("rung")) for r in rs), len(rs))),
                }
                for p, rs in ladder.items()
            },
            "c4_log_rho": {
                p: _quantiles([math.log(r["rho"]) for r in rs if r["rho"] > 0])
                for p, rs in ladder.items()
            },
            "c4_se_ratio": {
                p: direct_status(direct(p), truth(p)).get("se_ratio") for p in ("P-ok-SL", "P-ins")
            },
            "c4_sdr": _rate(c["ladder P-ok-SDR"]),
            "c4_ok": {
                "upward": _rate(c["ladder P-ok"]),
                "log_rho": _quantiles([math.log(r["rho"]) for r in ladder["P-ok"] if r["rho"] > 0]),
            },
        }
    )
    drift = {p: list(samples.get(("drift", p), [])) for p in ("P-ok", "P-slow")}
    out.update(
        {
            "c5_delta": {
                p: {
                    share: _quantiles([r["values"].get(f"delta_{share}", np.nan) for r in rs])
                    for share in ("0.5", "0.25")
                }
                for p, rs in drift.items()
            },
            "c5_beyond_tau": {
                p: float(np.mean([abs(r["values"].get("delta_0.5", 0.0)) > DRIFT_TAU for r in rs]))
                if rs
                else None
                for p, rs in drift.items()
            },
            "c5_padding": {
                p: float(sum(r["values"].get("padded_share_fits", 0.0) for r in rs))
                for p, rs in drift.items()
            },
            "c5_movement": {
                p: {
                    share: _movement(rs[0]["detail"], share) if rs else {}
                    for share in ("0.5", "0.25")
                }
                for p, rs in drift.items()
            },
            "c5_slow_direct": {
                str(n): direct_status(direct("P-slow", n), laws.lc_truth("P-slow"))
                for n in (N, study.SLOW_N)
            },
            "status": {
                f"{name}@{n}": direct_status(direct(name, n), truth(name))
                for (name, n) in study.DIRECT
            },
            "witnesses": witnesses.witness_verdicts(
                {name: list(samples.get(("witness", name), [])) for name in witnesses.WITNESSES}
            ),
        }
    )
    return out


#: Each "Printed:" item of plan 5.3 and its column in ``printed.csv`` (m11).
PRINTED: Mapping[str, str] = {
    "C1: the calibration slope's flag rate on P-gdrop": "c1_gdrop_slope_flag_rate",
    "C1: P-gSL's mechanism-slope rates": "c1_gsl_mechanism_slope_rate",
    "C1: per-node S / S* for P-ok, P-gSL and the oracle": "c1_ratio_quantiles",
    "C1: P-gdrop-IPSI's bias against P-ok-IPSI's": "c1_ipsi_bias",
    "C1: the randomized-PIT alternative's rates": "c1_pit_alternative_rates",
    "C1: G3, P-ok's count": "c1_ok_count",
    "C1: the oracle's family count against its exact rate": "c1_oracle_family",
    "C2: P-overfit-last's per-node slopes": "c2_overfit_last_slopes",
    "C2: P-ok-SL's per-node slopes": "c2_ok_sl_slopes",
    "C2: the slope SE against its spread, per pipeline": "c2_se_against_spread",
    "C2: G4, P-ok's count": "c2_ok_count",
    "C2: P-ok-SDR-SL's count beside G4s": "c2_sdr_sl_count",
    "C3: the valid pipelines' flag rates": "c3_valid_rates",
    "C3: the Hill reading's rate on every fitted ratio": "c3_hill_rates",
    "C3: the local tests": "c3_local_tests",
    "C3: the coverage oracle's family count": "c3_oracle_family",
    "C4: rates in both directions": "c4_rates",
    "C4: log rho": "c4_log_rho",
    "C4: the direct-simulation SE ratio": "c4_se_ratio",
    "C4: P-ok-SDR on 100 data sets": "c4_sdr",
    "C4: P-ok's ladder, a valid pipeline's rate (pilot review C, P1)": "c4_ok",
    "C5: Delta(1/2) and Delta(1/4)": "c5_delta",
    "C5: the share beyond DRIFT_TAU": "c5_beyond_tau",
    "C5: the padding counts": "c5_padding",
    "C5: the movement entries": "c5_movement",
    "C5: P-slow's direct simulation at both sizes": "c5_slow_direct",
    "Each pipeline's status": "status",
    "Section 4: each unit witness at its declared seed count": "witnesses",
}


def printed_frame(rows: pd.DataFrame, samples: Samples, record: PilotRecord | None) -> pd.DataFrame:
    """``printed.csv``: each printed reading, the rules' verdicts, the family table and the
    IPSI truth, one JSON value per row."""
    ipsi = ipsi_truth()
    readings = printed(rows, samples, ipsi)
    entries = [(item, column, readings[column]) for item, column in PRINTED.items()]
    if record is not None:
        probabilities = rules.family_probabilities(
            record.separations, g10=record.g10, g4s_switched=record.g4s_pilot
        )
        family = {"items": probabilities, "product": rules.family_product(probabilities)}
        entries.append(("The family table (plan 5.3)", "family", family))
    entries += [
        ("Each pipeline's description (pilot review C)", "pipelines", dict(laws.LABELS)),
        ("Each rule's verdict and counts", "rules", verdicts(rows, record)),
        ("The IPSI truth (stream ipsi_truth)", "ipsi_truth", ipsi),
    ]
    return pd.DataFrame(
        [
            {"column": column, "item": item, "value": json.dumps(value, sort_keys=True)}
            for item, column, value in entries
        ],
        columns=["column", "item", "value"],
    )


# ---- the pilot ---------------------------------------------------------------------------------


def pilot_verdicts(rows: pd.DataFrame, samples: Samples) -> dict[str, Any]:
    """The pilot's stop rules, the figures the record takes (plan 5.4), the measured seconds
    per key and the pilot's and the declared run's CPU-hours at those seconds."""
    c = counts(rows)
    stops = rules.pilot_stops(
        {
            "P-gdrop": c["history P-gdrop"][0],
            "P-overfit": c["slope P-overfit"][0],
            "P-ddrop": c["density P-ddrop"][0],
            "P-rdrop": c["balance P-rdrop"][0],
            "oracle-history": c["oracle history node"][0],
            "oracle-coverage": c["oracle coverage node"][0],
        }
    )
    separations = {
        "G2": (c["history P-gdrop"], c["history P-gSL"]),
        "G5": (c["slope P-overfit"], c["slope P-ok-SL"]),
        "G7": (c["density P-ddrop"], c["density P-dok"]),
        "G9": (c["balance P-rdrop"], c["balance P-rok"]),
    }
    g10 = rules.jeffreys_pass_probability(c["ladder P-ins"], c["ladder P-ok-SL"])
    sdr_sl = rows.loc[
        (rows["property"] == FAMILIES["slope"]) & (rows["cell"] == "P-ok-SDR-SL__slope")
    ]
    first = int(sdr_sl.loc[sdr_sl["replicate"] < rules.PILOT_SETS, "rejected"].sum())
    others = rules.family_product(rules.family_probabilities(separations, g10=g10))
    others /= rules.cap_probability(rules.LEVEL)  # G4s's nominal item, replaced if switched
    g4s, g4s_reason = rules.g4s_decision(
        c["slope P-ok-SDR"][0],
        first,
        c["slope P-ok-SDR-SL"][0],
        others,
        c["slope P-ok-SDR-SL"][1],
    )
    record = PilotRecord(
        c3=rules.adaptive_cap(c["history P-gSL"][0], c["history P-gSL"][1]),
        c4=rules.adaptive_cap(c["slope P-ok-SL"][0], c["slope P-ok-SL"][1]),
        g4s_pipeline=g4s,
        g4s_pilot=c["slope P-ok-SDR-SL"] if g4s == "P-ok-SDR-SL" else None,
        g10=g10,
        separations=separations,
    )
    probabilities = rules.family_probabilities(separations, g10=g10, g4s_switched=record.g4s_pilot)
    product = rules.family_product(probabilities)
    if product < rules.FAMILY_FLOOR:
        stops.append(
            f"the family product is {product:.3f} below {rules.FAMILY_FLOOR} (plan 5.3, the rule)"
        )
    truth = ipsi_truth()
    direct = {
        name: direct_status(
            samples.get(("direct", f"{name}@{N}"), []),
            float(truth["contrast"])
            if laws.PIPELINES[name].method == "ipsi"
            else laws.lc_truth(name),
        )
        for name, _ in study.PILOT_DIRECT
    }
    measured = {
        key: float(np.median([reading["key_seconds"] for reading in found]))
        for key, found in samples.items()
        if found
    }
    return {
        "stops": stops,
        "record": record,
        "g4s": g4s_reason,
        "family": {"items": probabilities, "product": product},
        "counts": c,
        "direct": direct,
        "ipsi_truth": truth,
        "seconds_per_key": {
            f"{kind} {pipeline}": value for (kind, pipeline), value in measured.items()
        },
        "pilot_cpu_hours": study.budget(PILOT, measured=measured),
    }


# ---- the declared rules of the failure accounting ----------------------------------------------


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(*cells_read: tuple[str, str]) -> pf.Reads:
    return lambda ctx, row: list(cells_read)


def _rules() -> tuple[pf.FamilyRule, ...]:
    # Not accountable: each gated row reads a rule across cells (a binomial count against a
    # declared range or cap, a pair of Clopper-Pearson intervals, an exact identity), and a lost
    # data set has no candidate value the study can defend, so a row whose cells lost one is red
    # at any bound. ``FAILURE_BOUND`` is 0 in any case.
    by_family: dict[str, list[Any]] = {}
    record = study.PILOT_RECORD
    for rule, (family, cell) in rule_cells(record).items():
        read = []
        for name in RULE_COUNTS[rule]:
            kind, counted = COUNT_CELLS[name]
            read.append((FAMILIES[kind], counted))
        if (family, cell) not in read:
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
    "COUNT_CELLS",
    "FAILURE_BOUND",
    "PILOT_LABEL",
    "PRINTED",
    "PRINTED_FILE",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "RULE_COUNTS",
    "counts",
    "declared_cells",
    "direct_status",
    "fit",
    "flags",
    "generate_property_artifacts",
    "generate_property_rows",
    "generate_shard_rows",
    "key_rows",
    "payloads",
    "pilot_payloads",
    "pilot_verdicts",
    "printed",
    "printed_frame",
    "role_of",
    "rule_cells",
    "shard_checkpoints",
    "shard_payloads",
    "split",
    "summarize_properties",
    "verdicts",
]
