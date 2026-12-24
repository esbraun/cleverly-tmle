"""X314 paired properties. One checkpoint contains both targets of one sample.

The property rows carry the reported numerical results (the scaled covariance control
for Dnegative) and lossless JSON for independent replay. EY1 carries the shared draw
metadata and diagnostics. The full readings are built one setting at a time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import t

from tests.parallel import STUDY_JOBS
from tests.studies import drtmle_sparse_support as study
from tests.studies import drtmle_sparse_support_metrics as metrics
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.replication import fit_properties, recorded_failures

STUDY = study.STUDY
FAILURE_BOUND = 0.0
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
READINGS_ARTIFACT = "sparse-support-readings.csv"
# Even a perfect detection rate needs 528 observations to clear the 99% lower bound.
DIFFERENTIAL_BUDGET = 640
Key = tuple[study.Job, int]


@dataclass(frozen=True)
class DeclaredCell:
    property: str
    cell: str
    role: str
    n: int


def _role(setting: str, target: str) -> str:
    if setting == "Dnegative" or (setting, target) == ("L", "ATE"):
        return "control"
    if setting in ("D", "S", "SW", "W"):
        return "positive"
    return "diagnostic"


def declared_cells() -> tuple[DeclaredCell, ...]:
    return tuple(
        DeclaredCell(study.FAMILY, f"{setting}__{target}", _role(setting, target), n)
        for setting, (n, _) in study.CELLS.items()
        if setting != study.PRIMARY_SCENARIO
        for target in metrics.TARGETS
    )


def differential_cells() -> tuple[str, ...]:
    return tuple(f"{spec.property}/{spec.cell}" for spec in declared_cells())


def payloads(budget: int | None = None) -> list[Key]:
    """Only the declared two-draw smoke may substitute for registration."""
    if budget is not None and budget != study.DEVELOPMENT["smoke"]:
        raise ValueError("X314 property smoke requires exactly two replicates")
    jobs, _ = study.phase_jobs("registered" if budget is None else "smoke")
    return [
        (jobs[setting, draw], budget or count)
        for setting, (_, count) in study.CELLS.items()
        if setting != study.PRIMARY_SCENARIO
        for draw in range(budget or count)
    ]


def shard_payloads(shard: tuple[int, int], budget: int | None = None) -> list[Key]:
    index, total = shard
    if not 1 <= index <= total:
        raise ValueError(f"invalid shard {index}/{total}")
    return [k for k in payloads(budget) if k[0].draw * total // k[1] == index - 1]


def _cells_of(key: Key) -> list[str]:
    return [f"{study.FAMILY}/{key[0].cell}__{target}" for target in metrics.TARGETS]


def _cell_of(key: Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: Key) -> int:
    return key[0].draw


def _seed_of(key: Key) -> int:
    return key[0].draw_seed


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    keys = payloads(budget) if shard is None else shard_payloads(shard, budget)
    return [("properties", _cell_of(key), _replicate_of(key)) for key in keys]


def _draw(key: Key) -> tuple[pd.DataFrame, list[str]]:
    return study.draw_job(key[0])


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _row(key: Key, record: dict, target: str) -> dict:
    job, count = key
    x = record[target]
    report = x["negative"] if job.cell == "Dnegative" else x
    covered = report["lower"] <= x["truth"] <= report["upper"]
    audit = {target: x}
    if target == "EY1":
        audit.update({k: v for k, v in record.items() if k not in metrics.TARGETS})
    return {
        "property": study.FAMILY,
        "cell": f"{job.cell}__{target}",
        "role": _role(job.cell, target),
        "replicate": job.draw,
        "n": record["n"],
        "requested_replicates": count,
        "failed_replicates": 0,
        "truth": x["truth"],
        "estimate": x["point"],
        "std_error": report["se"],
        "covered": int(covered),
        "rejected": int(not covered),
        "phase": job.phase,
        "sparse": x["status"] == "sparse_arm_plugin",
        "unlabelled": not x["superseded"] and not x["final"],
        "incremental": x["status"] == "sparse_arm_plugin" and not x["calibrated"],
        "audit": _json(audit),
        "pair_digest": study._digest(record),
    }


def _fit_key(key: Key, sample: tuple[pd.DataFrame, list[str]]) -> list[dict]:
    record = study.fit_job(key[0], sample)
    return [_row(key, record, target) for target in metrics.TARGETS]


def _fit(keys: list[Key], n_jobs: int) -> pd.DataFrame:
    outcomes = fit_properties(
        keys,
        _fit_key,
        draw=_draw,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        seed_of=_seed_of,
        n_jobs=n_jobs,
    )
    # Keep each cell contiguous if the shared Parquet writer has to split the file.
    return pd.DataFrame.from_records(
        pair[i] for i in range(len(metrics.TARGETS)) for pair in outcomes
    )


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    return _fit(payloads(budget), n_jobs)


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    return _fit(shard_payloads(shard, budget), n_jobs)


def _phase(rows: pd.DataFrame) -> str:
    phases = set(rows["phase"])
    if len(phases) != 1 or not phases <= {"registered", "smoke"}:
        raise ValueError("mixed or invalid property phases")
    if set(rows["cell"]) != {spec.cell for spec in declared_cells()}:
        raise ValueError("missing or unexpected property cells")
    return phases.pop()


def audit_records(rows: pd.DataFrame, setting: str, phase: str) -> list[dict]:
    """Rejoin target halves by draw, checking the scheduled seeds and published projections."""
    jobs, _ = study.phase_jobs(phase)
    count = study.DEVELOPMENT.get(phase, study.CELLS[setting][1])
    pairs = [
        rows.loc[rows["cell"] == f"{setting}__{target}"].sort_values("replicate")
        for target in metrics.TARGETS
    ]
    ids = pairs[0]["replicate"].tolist()
    failed = count - len(ids)
    if (
        not ids
        or ids != sorted(set(ids) & set(range(count)))
        or pairs[1]["replicate"].tolist() != ids
    ):
        raise ValueError(f"missing or duplicate draw in {setting}")
    result = []
    for left, right in zip(*(p.to_dict("records") for p in pairs), strict=True):
        draw = left["replicate"]
        job = jobs[setting, draw]
        record = json.loads(left["audit"]) | json.loads(right["audit"])
        study._validate(job, record)
        for target, saved in zip(metrics.TARGETS, (left, right), strict=True):
            expected = _row((job, count), record, target)
            expected["failed_replicates"] = failed
            if any(saved[k] != v for k, v in expected.items()):
                raise ValueError(f"property replay mismatch for {setting}/{target}/{draw}")
        result.append(record)
    return result


def _measure(setting: str, target: str, part: pd.DataFrame, seed: int) -> dict:
    """Read only the statistics used by gates, including on perturbed differential rows."""
    if _role(setting, target) == "diagnostic":
        return {}
    point = part["estimate"].to_numpy(dtype=float)
    se = part["std_error"].to_numpy(dtype=float)
    covered = part["covered"].to_numpy(dtype=bool)
    full = np.ones(len(point), dtype=bool)
    kept = part["unlabelled"].to_numpy(dtype=bool)
    sparse = part["sparse"].to_numpy(dtype=bool)

    def calibration(mask: np.ndarray) -> dict:
        p, s = point, se
        boot = {}
        if target == "EY1":
            if not ((p > 0) & (p < 1)).all():
                return {
                    "inference": {"resolved": False},
                    "coverage": metrics._rate(int(covered[mask].sum()), int(mask.sum())),
                }
            p, s = logit(p), s / (p * (1 - p))
        if mask.sum() >= 2 and np.ptp(p[mask]) > 0:
            boot = metrics._bootstrap(
                p, s, mask, seed, replicates=STUDY.margins.bootstrap_replicates
            )
        return {
            "inference": {"resolved": "mean" in boot, "bootstrap": boot},
            "coverage": metrics._rate(int(covered[mask].sum()), int(mask.sum())),
        }

    groups: dict[str, Any] = {"all": {}, "final_unlabelled": {}}
    report: dict[str, Any] = {"groups": groups}
    if setting in ("S", "SW"):
        groups["final_sparse"] = {"share": metrics._rate(int(sparse.sum()), len(full))}
        report["incremental"] = metrics._rate(int(part["incremental"].sum()), len(full))
        if kept.sum() >= 3000:
            groups["final_unlabelled"] = calibration(kept)
    elif setting in ("D", "W"):
        groups["all"] = calibration(full)
        groups["final_unlabelled"] = groups["all"].copy() if kept.all() else calibration(kept)
    elif setting == "Dnegative":
        report["negative"] = calibration(full)
    elif setting == "L":
        inference: dict[str, Any] = {}
        if np.ptp(point) > 0:
            bias = (point.mean() - part["truth"].iloc[0]) / point.std(ddof=1)
            half = t.ppf(0.995, len(point) - 1) / np.sqrt(len(point))
            inference["bias_ci"] = [bias - half, bias + half]
        groups["all"] = {"inference": inference}
    groups["final_unlabelled"]["share"] = metrics._rate(int(kept.sum()), len(full))
    return report


def _checks(setting: str, target: str, part: pd.DataFrame, seed: int) -> dict[str, bool]:
    report = _measure(setting, target, part, seed)
    return metrics.gates(setting, target, report) if report else {}


def _inside_bands(group: dict) -> bool:
    """Independently read every 99% calibration interval on its matched scale."""
    inference = group["inference"]
    if not inference["resolved"]:
        return False
    coverage = group["coverage"]["ci"]
    ratios = inference["bootstrap"]
    return (
        min(coverage) >= 0.92
        and max(coverage) <= 0.98
        and all(
            0.93 <= endpoint <= 1.07
            for statistic in ("mean", "median")
            for endpoint in ratios[statistic]["ci"]
        )
    )


def _independent_checks(setting: str, target: str, report: dict) -> dict[str, bool]:
    """Restate the declaration from measured endpoints, without consulting the verdicts."""
    if setting in ("S4000", "S16000", "DA") or (setting, target) == ("L", "EY1"):
        return {}
    groups = report["groups"]
    remaining = groups["final_unlabelled"]
    if setting in ("S", "SW"):
        checks = {"detection": groups["final_sparse"]["share"]["ci"][0] >= 0.99}
        if setting == "S":
            checks["incremental"] = report["incremental"]["ci"][0] >= 0.50
        if remaining["share"]["count"] >= 3000:
            checks["unlabelled_calibration"] = _inside_bands(remaining)
        return checks
    if setting in ("D", "W"):
        return {
            "yield": remaining["share"]["ci"][0] >= 0.99,
            "all_calibration": _inside_bands(groups["all"]),
            "unlabelled_calibration": _inside_bands(remaining),
        }
    if setting == "Dnegative":
        negative = report["negative"]
        inference = negative["inference"]
        ready = inference["resolved"]
        return {
            "coverage_rejected": negative["coverage"]["ci"][1] < 0.92,
            "mean_rejected": ready and inference["bootstrap"]["mean"]["ci"][1] < 0.93,
            "median_rejected": ready and inference["bootstrap"]["median"]["ci"][1] < 0.93,
        }
    if (setting, target) == ("L", "ATE"):
        interval = groups["all"]["inference"].get("bias_ci")
        return {"bias_direction": interval is not None and interval[1] < -0.25}
    raise ValueError(f"undeclared property gate {setting}/{target}")


def readings_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Replay all declared draws, including the unscaled Dnegative reports and every subset."""
    phase = _phase(rows)
    _, seeds = study.phase_jobs(phase)
    readings = []
    for setting in study.CELLS:
        if setting == study.PRIMARY_SCENARIO:
            continue
        records = audit_records(rows, setting, phase)
        count = study.DEVELOPMENT.get(phase, study.CELLS[setting][1])
        missing = sorted(set(range(count)) - {r["draw"] for r in records})
        if missing:
            # The driver reconciles the missing draws with the actual failure records.
            # Never run the scientific gates on the surviving subset.
            report = {"missing_draws": missing, "failed": True}
        else:
            report = metrics.summarize(setting, records, phase=phase, bootstrap_seed=seeds[setting])
        del records
        if phase == "registered" and not missing:
            for target in metrics.TARGETS:
                part = rows.loc[rows["cell"] == f"{setting}__{target}"].sort_values("replicate")
                expected = _independent_checks(setting, target, report[target])
                if (
                    report[target]["gates"] != expected
                    or _checks(setting, target, part, seeds[setting]) != expected
                ):
                    raise ValueError(f"property gates disagree with replay for {setting}/{target}")
        readings.append({"setting": setting, "phase": phase, "readings": _json(report)})
    return pd.DataFrame(readings)


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    return rows, {READINGS_ARTIFACT: readings_table(pf.stamp(rows, recorded_failures()))}


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Read the paired gates. A two-draw smoke checks structure alone."""
    phase = _phase(rows)
    _, seeds = study.phase_jobs(phase)
    summary, rates = property_verdicts.apply_shared_verdicts(
        rows.loc[:, list(REPLICATE_COLUMNS)], STUDY, rate_labels=()
    )
    # Only the differential edits the standard columns while retaining the original
    # audit. The driver and the evidence replay require every draw and exact projections.
    differential = (
        phase == "registered"
        and STUDY.margins.bootstrap_replicates == pf.DIFFERENTIAL_BOOTSTRAP
        and set(rows["requested_replicates"]) == {DIFFERENTIAL_BUDGET}
    )
    if not differential:
        for setting in study.CELLS:
            if setting != study.PRIMARY_SCENARIO:
                audit_records(rows, setting, phase)
    passed = {}
    for cell, group in rows.groupby("cell", observed=True):
        setting, target = cell.split("__")
        if group["failed_replicates"].any():
            passed[cell] = False
            continue
        checks = (
            {}
            if phase == "smoke"
            else _checks(setting, target, group.sort_values("replicate"), seeds[setting])
        )
        passed[cell] = all(checks.values())
    summary["passed"] = summary["cell"].map(passed)
    return property_verdicts.finish(summary, rates)


def _read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
    part = ctx.cell(study.FAMILY, row["cell"]).sort_values("replicate")
    setting, target = row["cell"].split("__")
    passed = not part["failed_replicates"].any()
    if passed and part["phase"].iloc[0] != "smoke":
        _, seeds = study.phase_jobs("registered")
        endpoints = _measure(setting, target, part, seeds[setting])
        checks = _independent_checks(setting, target, endpoints)
        passed = bool(checks) and all(checks.values())
    return pf.Judged(0.0 if passed else -1.0, passed)


PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({study.FAMILY}),
        shared="summarize_properties",
        clauses=(
            pf.unaccountable_clause(
                "paired sparse support gates",
                statistic="exact identities, label rates, paired subset intervals and controls",
                read=_read,
                applies=pf.roles("positive", "control"),
            ),
        ),
    ),
)
