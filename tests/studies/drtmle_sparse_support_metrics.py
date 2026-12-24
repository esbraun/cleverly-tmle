"""X314 paired audit summaries. Only the registered stream gets a scientific verdict."""

from __future__ import annotations

import math
from collections import Counter
from functools import cache
from typing import Any

import numpy as np
from scipy.special import logit
from scipy.stats import t

from tests.studies.drtmle_sparse_support_laws import truths
from tests.studies.drtmle_sparse_support_readings import validate_interval
from tests.studies.evidence.inference import clopper_pearson

REGISTERED = {
    "S4000": 3200,
    "S": 4400,
    "S16000": 3200,
    "SW": 4400,
    "D": 4400,
    "W": 4400,
    "DA": 3200,
    "L": 3200,
    "Dprimary": 1200,
    "Dnegative": 1200,
}
TARGETS = ("EY1", "ATE")
RULES = ("old", "calibrated", "floors", "final")
BOOTSTRAPS = 10_000
EXTENSION_DRAWS = 6400
Record = dict[str, Any]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


@cache
def _truths(setting: str) -> Record:
    return truths(setting)


def _check_rules(x: Record, target: str, floor: int) -> None:
    arms = x["arms"]
    _require(set(arms) == ({"1"} if target == "EY1" else {"0", "1"}), "missing arm")
    raw = min(a["raw"] for a in arms.values())
    _require(
        raw > 0
        and (raw < floor) == x["old"]
        and math.isclose(x["label_count"], raw, rel_tol=1e-11, abs_tol=1e-12),
        "old count",
    )
    _require(
        x["superseded"] == (x["status"] not in ("influence_curve", "sparse_arm_plugin")),
        "superseded",
    )
    calibrated = floors = sensitive = False
    for arm in arms.values():
        m = arm["m"]
        _require(m > 0, "empty arm")
        for source in ("calibrated", "coefficient"):
            c = arm[source]
            _require(0 < c <= m + 1e-8, "bad count")
            t2 = max(0.0, 1 / c - 1 / m)
            _require(math.isclose(arm["t_" + source] ** 2, t2, abs_tol=1e-12), "wrong sensitivity")
            sensitive |= t2 > 0.07**2
        calibrated |= arm["calibrated"] < floor
        floors |= arm["coefficient"] < floor
    _require(
        x["old"] == (x["before"]["status"] == "sparse_arm_plugin")
        and x["final"] == (x["status"] == "sparse_arm_plugin"),
        "status mismatch",
    )
    calibrated |= x["old"]
    floors |= calibrated
    _require(
        (x["calibrated"], x["floors"], x["final"]) == (calibrated, floors, floors or sensitive),
        "wrong decision",
    )


def validate_row(row: Record) -> None:
    """Reject a failed audit before it can enter a checkpoint or denominator."""
    setting = row["setting"]
    expected = _truths(setting)
    if setting == "Dnegative":
        from tests.studies.drtmle_sparse_support_readings import control_reports

        inputs = row["ATE"]["control_inputs"]
        for factor in (1.0, 0.70):
            for target, values in control_reports(**inputs, factor=factor).items():
                stored = row[target] if factor == 1.0 else row[target]["negative"]
                for field, value in values.items():
                    if field != "correlation" or factor != 1.0:
                        _require(
                            math.isclose(stored[field], value, rel_tol=1e-10, abs_tol=1e-12),
                            f"covariance replay {target} {field}",
                        )
    diag = row["diagnostics"]
    _require(diag["numerical_identity"] is True and diag["rule_agreement"] is True, "failed audit")
    _require(
        row["check_bypass"] is (row["draw"] < 20) and diag["bypass"] is row["check_bypass"],
        "bypass",
    )
    _require(
        type(diag["converged"]) is bool and isinstance(diag["warnings"], list), "exit diagnostics"
    )
    for target in TARGETS:
        x = row[target]
        _require(
            math.isclose(x["truth"], expected[target], rel_tol=0, abs_tol=1e-12), "wrong truth"
        )
        _require(x["scale"] == ("logit" if target == "EY1" else "identity"), "wrong scale")
        validate_interval(target, x["interval"])
        _require(target != "EY1" or 0 < x["point"] < 1, "undefined logit")
        _require(all(type(x[k]) is bool for k in (*RULES, "superseded")), "non-boolean rule")
        _require([x[k] for k in RULES] == sorted(x[k] for k in RULES), "non-nested rules")
        _require(isinstance(x["support"], str) and isinstance(x["status"], str), "classification")
        _check_rules(x, target, 160 if setting == "L" else 20)
        for k in ("interval", "df"):
            _require(x[k] == x["before"][k], f"moved {k}")
        for k in ("point", "se", "lower", "upper", "label_count", "margin", "multiplier"):
            _require(
                math.isfinite(x[k]) and float(x[k]).hex() == float(x["before"][k]).hex(),
                f"moved {k}",
            )
        _require(x["se"] > 0 and x["lower"] <= x["point"] <= x["upper"], "invalid inference")
        if setting == "Dnegative":
            neg = x["negative"]
            _require(
                math.isclose(neg["se"], 0.70 * x["se"], rel_tol=1e-10, abs_tol=1e-14)
                and x["lower"] < neg["lower"] <= x["point"] <= neg["upper"] < x["upper"],
                "invalid negative",
            )
        if setting == "W":
            _require(
                math.isfinite(x["main_only_se"]) and x["main_only_se"] > 0, "invalid main-only SE"
            )


def _rate(count: int, total: int) -> Record:
    result: Record = {"count": count, "denominator": total, "fraction": None, "ci": None}
    if total:
        interval = clopper_pearson(count, total, confidence_level=0.99)
        result.update(fraction=count / total, ci=[interval.low, interval.high])
    return result


def _bootstrap(
    points: np.ndarray,
    errors: np.ndarray,
    selected: np.ndarray,
    seed: int,
    *,
    replicates: int | None = None,
) -> Record:
    """Restart the same stream for every projection of the same complete draws."""
    if replicates is None:
        replicates = BOOTSTRAPS
    rng = np.random.default_rng(seed)
    n = len(points)
    samples = []
    for start in range(0, replicates, 100):
        index = rng.integers(n, size=(min(100, replicates - start), n))
        # Compact selected rows without changing the draw's resampling weight.
        keep = selected[index]
        count = keep.sum(axis=1)
        for size in np.unique(count):
            if size < 2:
                continue
            batch = count == size
            ids = index[batch][keep[batch]].reshape(-1, size)
            y = points[ids]
            valid = np.ptp(y, axis=1) > 0
            sd = y[valid].std(axis=1, ddof=1)
            se = errors[ids[valid]]
            samples.append(
                np.column_stack(
                    (
                        se.mean(axis=1) / sd,
                        np.median(se, axis=1) / sd,
                        np.sqrt((se**2).mean(axis=1)) / sd,
                    )
                )
            )
    values = np.concatenate(samples) if samples else np.empty((0, 3))
    result: Record = {"attempted": replicates, "valid": len(values)}
    if len(values) == replicates and np.isfinite(values).all() and (values > 0).all():
        for name, v in zip(("mean", "median", "rms"), values.T, strict=True):
            result[name] = {
                "ci": np.quantile(v, [0.005, 0.995]).tolist(),
                "tau": float(np.log(v).std(ddof=1) * math.sqrt(selected.sum())),
            }
    return result


def _scale(
    point: np.ndarray, truth: float, se: np.ndarray, width: np.ndarray, mask: np.ndarray, seed: int
) -> Record:
    y = point[mask]
    s = se[mask]
    result: Record = {"truth": truth, "resolved": False}
    if len(y) == 0:
        return result
    result.update(
        bias=float(y.mean() - truth),
        se_quantiles=np.quantile(s, [0.025, 0.25, 0.5, 0.75, 0.975]).tolist(),
        width_mean=float(width[mask].mean()),
        width_quantiles=np.quantile(width[mask], [0.025, 0.5, 0.975]).tolist(),
    )
    if len(y) < 2 or np.ptp(y) == 0:
        return result
    sd = float(y.std(ddof=1))
    bias = result["bias"] / sd
    half = float(t.ppf(0.995, len(y) - 1) / math.sqrt(len(y)))
    boot = _bootstrap(point, se, mask, seed)
    result.update(
        sd=sd,
        standardized_bias=bias,
        bias_ci=[bias - half, bias + half],
        mean=float(s.mean() / sd),
        median=float(np.median(s) / sd),
        rms=float(np.sqrt(np.mean(s**2)) / sd),
        bootstrap=boot,
        resolved="mean" in boot,
    )
    return result


def _groups(
    records: list[Record],
    masks: dict[str, np.ndarray],
    seed: int,
    *,
    negative: bool = False,
    main_only: bool = False,
) -> Record:
    point = np.array([x["point"] for x in records], dtype=float)
    truth = records[0]["truth"]
    reports = [x["negative"] for x in records] if negative else records
    se = np.array([x["main_only_se" if main_only else "se"] for x in reports], dtype=float)
    lower = np.array([x["lower"] for x in reports])
    upper = np.array([x["upper"] for x in reports])
    covered = (lower <= truth) & (truth <= upper)
    on_logit = records[0]["scale"] == "logit"
    if on_logit and not main_only:
        _require(bool(((lower > 0) & (upper < 1)).all()), "undefined logit width")
    result: Record = {}
    unique: dict[bytes, Record] = {}
    for name, mask in masks.items():
        key = mask.tobytes()
        if key not in unique:
            count = int(mask.sum())
            original = _scale(point, truth, se, upper - lower, mask, seed)
            inference = (
                _scale(
                    logit(point),
                    float(logit(truth)),
                    se / (point * (1 - point)),
                    logit(upper) - logit(lower),
                    mask,
                    seed,
                )
                if on_logit
                else original
            )
            item = {
                "share": _rate(count, len(records)),
                "original": original,
                "inference": inference,
            }
            if main_only:
                # This diagnostic has no interval or coverage of its own.
                for scope in (original, inference):
                    for k in ("width_mean", "width_quantiles"):
                        scope.pop(k, None)
            else:
                item["coverage"] = _rate(int(covered[mask].sum()), count)
            unique[key] = item
        result[name] = unique[key]
    return result


def _calibrated(group: Record) -> bool:
    summary = group["inference"]
    if not summary["resolved"]:
        return False
    low, high = group["coverage"]["ci"]
    return (
        low >= 0.92
        and high <= 0.98
        and all(
            summary["bootstrap"][leg]["ci"][0] >= 0.93
            and summary["bootstrap"][leg]["ci"][1] <= 1.07
            for leg in ("mean", "median")
        )
    )


def gates(setting: str, target: str, report: Record) -> dict[str, bool]:
    """Read the registered gates from a recomputation of the paired summaries."""
    groups = report["groups"]
    all_rows = groups["all"]
    unlabelled = groups["final_unlabelled"]
    checks: dict[str, bool] = {}
    if setting in ("S", "SW"):
        checks["detection"] = groups["final_sparse"]["share"]["ci"][0] >= 0.99
        if setting == "S":
            checks["incremental"] = report["incremental"]["ci"][0] >= 0.50
        if unlabelled["share"]["count"] >= 3000:
            checks["unlabelled_calibration"] = _calibrated(unlabelled)
    if setting in ("D", "W"):
        checks["yield"] = unlabelled["share"]["ci"][0] >= 0.99
        checks["all_calibration"] = _calibrated(all_rows)
        checks["unlabelled_calibration"] = _calibrated(unlabelled)
    if setting == "Dnegative":
        neg = report["negative"]
        inference = neg["inference"]
        checks["coverage_rejected"] = neg["coverage"]["ci"][1] < 0.92
        for leg in ("mean", "median"):
            checks[f"{leg}_rejected"] = (
                inference["resolved"] and inference["bootstrap"][leg]["ci"][1] < 0.93
            )
    if setting == "L" and target == "ATE":
        checks["bias_direction"] = all_rows["inference"].get("bias_ci", [None, math.inf])[1] < -0.25
    return checks


def summarize(setting: str, rows: list[Record], *, phase: str, bootstrap_seed: int) -> Record:
    """Recompute every subset, including all exits with numerical results."""
    from tests.studies.drtmle_sparse_support import CELLS

    n, registered = CELLS[setting]
    _require(registered == REGISTERED[setting], "registered denominator mismatch")
    sizes = {"registered": registered, "pilot": 400, "smoke": 2}
    if phase in ("extension", "ext_smoke", "pooled"):
        _require(setting in ("D", "W"), "wrong extension setting")
        sizes.update(extension=EXTENSION_DRAWS, ext_smoke=2)
    # Keep both blocks' draw numbers intact for the paired bypass audit.
    phases = ("pilot", "extension") if phase == "pooled" else (phase,)
    expected = [(p, i) for p in phases for i in range(sizes[p])]
    size = len(expected)
    law = "S" if setting in ("S4000", "S16000") else setting
    rows = sorted(rows, key=lambda row: (row["phase"] == "extension", row["draw"]))
    _require([(row["phase"], row["draw"]) for row in rows] == expected, "draw denominator")
    for row in rows:
        _require((row["setting"], row["n"]) == (law, n), "wrong cell")
        validate_row(row)
    diagnostics = [row["diagnostics"] for row in rows]
    result: Record = {
        "setting": setting,
        "phase": phase,
        "n": n,
        "draws": size,
        "bootstrap_seed": bootstrap_seed,
        "bypasses": sum(d["bypass"] for d in diagnostics),
        "converged": _rate(sum(d["converged"] for d in diagnostics), size),
        "warnings": dict(Counter(w for d in diagnostics for w in d["warnings"])),
        "warned": _rate(sum(bool(d["warnings"]) for d in diagnostics), size),
        "numerical_failures": 0,
        "exits": dict(Counter(d["exit_reason"] for d in diagnostics)),
        "fallbacks": sum(len(d["fallbacks"]) for d in diagnostics),
        "crossings": sum(len(d["crossings"]) for d in diagnostics),
        "rounds_quantiles": np.quantile(
            [d["rounds"] for d in diagnostics], [0, 0.5, 0.95, 1]
        ).tolist(),
    }
    if setting == "DA":
        result["rmse_quantiles"] = {
            k: np.quantile([d["rmse"][k] for d in diagnostics], [0.025, 0.5, 0.975]).tolist()
            for k in ("g", "q0", "q1")
        }
    for target in TARGETS:
        records = [row[target] for row in rows]
        full = {"all": np.ones(size, dtype=bool)}
        masks = full.copy()
        eligible = np.array([not x["superseded"] for x in records])
        for rule in RULES:
            flags = np.array([x[rule] for x in records])
            masks[rule + "_sparse"] = flags
            masks[rule + "_unlabelled"] = eligible & ~flags
        report: Record = {
            "groups": _groups(records, masks, bootstrap_seed),
            "incremental": _rate(sum(x["final"] and not x["calibrated"] for x in records), size),
            "superseded": _rate(int((~eligible).sum()), size),
            "support": dict(Counter(x["support"] for x in records)),
            "status": dict(Counter(x["status"] for x in records)),
            "leverage_quantiles": np.quantile(
                [x["multiplier"] for x in records], [0.025, 0.5, 0.975]
            ).tolist(),
            "arm_quantiles": {
                arm: {
                    k: np.quantile(
                        [x["arms"][arm][k] for x in records], [0.025, 0.5, 0.975]
                    ).tolist()
                    for k in (
                        "m",
                        "raw",
                        "calibrated",
                        "coefficient",
                        "t_calibrated",
                        "t_coefficient",
                    )
                }
                for arm in records[0]["arms"]
            },
        }
        if setting == "Dnegative":
            report["negative"] = _groups(records, full, bootstrap_seed, negative=True)["all"]
        if setting == "W":
            report["main_only"] = _groups(records, full, bootstrap_seed, main_only=True)["all"]
        if setting in ("S", "SW", "S4000", "S16000"):
            report["unlabelled_below_3000"] = (
                report["groups"]["final_unlabelled"]["share"]["count"] < 3000
            )
            report["median_below_band"] = (
                report["groups"]["all"]["original"].get("median", math.inf) < 0.93
            )
        # The shared performance table alone gates Dprimary on the level scale.
        # The matched logit analysis of EY1 is descriptive in this stream.
        if phase == "registered" and setting != "Dprimary":
            report["gates"] = gates(setting, target, report)
        result[target] = report
    return result
