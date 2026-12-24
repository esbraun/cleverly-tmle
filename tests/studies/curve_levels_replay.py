"""X316 G14 auxiliary audit. Invoke HEAD script with -I from each pinned
worktree. One serial process per side and shard. No job dispatch.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE = "db5a9683934db995ba3cf55a94ab8915f22b5108"
SCRIPT = Path(__file__).resolve()
HEAD_ROOT = SCRIPT.parents[2]
SOURCE = Path("tests/canonical/point_survival")
HASHES = {
    "properties.csv": "379ad06243350ced1878e4f27488bf01d918b5e319a1b353200799129ec53174",
    "property-replicates.parquet": "3538e9b62ca283117bbce541de58ce8f016379f0f6900d2f0f687720674c16b4",
}
SLUG = "point-treatment-survival"
FAMILY = "interval_calibration"
LABEL = "three_arm_t3"
CELL = LABEL + "__correctly_specified"
TARGET = "ate_regimen[arm2 vs arm0 @ t=3]"
ROW = "G14.three_arm"
R = 1600
N = 2000
ARMS = {"arm0": 0, "arm1": 1, "arm2": 2}
SIDES = ("base", "head")
THREADS = ("OMP", "OPENBLAS", "MKL", "VECLIB_MAXIMUM", "NUMEXPR")
Record = dict[str, Any]


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise ValueError(f"X316 replay: {detail}")


def _json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _array(values: Any) -> str:
    return _digest(np.asarray(values, dtype="<f8").tobytes())


def seed(i: int) -> int:
    """Original stream, checked against the owner before fitting."""
    _require(type(i) is int and 0 <= i < R, "index")
    labels = "\x1f".join(("property_sample", FAMILY, LABEL, str(i)))
    key = int.from_bytes(hashlib.blake2b(labels.encode(), digest_size=8).digest(), "big")
    return int(np.random.SeedSequence(2026106001, spawn_key=(key,)).generate_state(1)[0])


def _payload(i: int) -> list[Any]:
    return [FAMILY, LABEL, "both_correct", i, N, R, LABEL]


def _ids(phase: str, index: int, shards: int) -> range:
    _require(1 <= shards <= R and 1 <= index <= shards, "shard")
    if phase == "smoke":
        _require(index == 1, "serial smoke")
        return range(2)
    _require(phase == "shard", "phase")
    return range(index - 1, R, shards)


def _compare(actual: Record, expected: Record) -> None:
    """Historical manifest's non-band paired tolerance, numeric readings only."""
    _require(actual.keys() == expected.keys(), "replicate fields")
    for key, original in expected.items():
        value = actual[key]
        if key in ("truth", "estimate", "std_error"):
            _require(abs(value - original) <= 1e-9 * max(1, abs(original)), key)
        else:
            _require(value == original, key)


def _evidence(root: Path) -> list[Record]:
    path = root / SOURCE
    manifest = json.loads((path / "manifest.json").read_bytes())
    _require(manifest["slug"] == SLUG, "owner")
    for name, digest in HASHES.items():
        _require(manifest["sha256"][name] == digest == _digest((path / name).read_bytes()), name)

    def cell(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[(frame["property"] == FAMILY) & (frame["cell"] == CELL)]

    (summary,) = cell(pd.read_csv(path / "properties.csv")).to_dict("records")
    _require(
        (
            summary["role"],
            summary["n"],
            summary["replicates"],
            summary["failed_replicates"],
            summary["passed"],
            summary["property_passed"],
        )
        == ("positive", N, R, 0, True, True),
        "committed losses or verdict",
    )
    frame = cell(pd.read_parquet(path / "property-replicates.parquet")).sort_values("replicate")
    _require(frame.replicate.tolist() == list(range(R)), "replicate coverage")
    records = frame.to_dict("records")
    for i, row in enumerate(records):
        _compare(
            row,
            {
                "property": FAMILY,
                "cell": CELL,
                "replicate": i,
                "role": "positive",
                "n": N,
                "requested_replicates": R,
                "failed_replicates": 0,
                "truth": summary["truth"],
                "estimate": row["estimate"],
                "std_error": row["std_error"],
                "covered": int(row["covered"]),
                "rejected": int(row["rejected"]),
            },
        )
        _require(row["covered"] in (0, 1) and row["rejected"] in (0, 1), "confidence decision")
    return records


def _effective(weights: Any, share: Any) -> float:
    denominator = float(np.sum(weights**2 * share))
    return float(np.sum(weights * share)) ** 2 / denominator if denominator else 0.0


def _nodes(frame: pd.DataFrame, fit: Any) -> list[Record]:
    """Independent eligibility and pre-scaling target from the wide draw and retained fit."""
    plan, k = ARMS[fit.regimen.label], fit.horizon
    w = fit.obs_weights
    _require(fit.cause is None and np.all(fit.assignment == plan), "contributor")
    _require(np.array_equal(w, np.ones(len(frame))), "original weights")
    steps = {s.time: s for s in fit.steps}
    _require(len(steps) == len(fit.steps) == k and set(steps) == set(range(1, k + 1)), "steps")
    risk = np.ones(len(w), dtype=bool)
    nodes = []
    for t in range(1, k + 1):
        step = steps[t]
        mask = risk & (frame["A"].to_numpy() == plan) & (frame[f"C{t}"].to_numpy() == 1)
        _require(
            np.array_equal(step.at_risk, risk)
            and np.array_equal(step.trained_on, mask)
            and mask.any(),
            "training or risk mask",
        )
        event = frame[f"Y{t}"].to_numpy()
        carried = 0 if t == k else steps[t + 1].targeted[mask]
        z = event[mask] + (1 - event[mask]) * carried
        _require(
            step.regression_target is None and np.array_equal(step.pseudo_outcome[mask], z),
            "pseudo-outcome",
        )
        constant = "all zero" if np.all(z == 0) else "all one" if np.all(z == 1) else None
        weights = w[mask]
        y = np.clip(z, 0, 1)
        nodes.append(
            {
                "plan": plan,
                "horizon": k,
                "visit": t,
                "cause": None,
                "cause_index": 0,
                "reason": constant,
                "mask": _array(mask),
                "risk": _array(risk),
                "weights": _array(w),
                "target": _array(z),
                "initial": _array(step.initial),
                "targeted": _array(step.targeted),
                "plan_rows": _effective(weights, 1),
                "events": 4 * min(_effective(weights, y), _effective(weights, 1 - y)),
            }
        )
        risk = mask & (event == 0)
    return nodes


def _ratio(item: Any, node: Record, side: str) -> Record:
    r = item.ratio
    t, k, arm = node["visit"], node["horizon"], node["plan"]
    _require(
        (item.role, item.plan, item.visit, item.horizon, item.cause, item.lower_bound)
        == ("outcome", f"arm{arm}", t, k, None, False),
        "ratio identity",
    )
    columns = (7, 15, 23 if side == "base" else 31)[t - 1]
    _require(
        r.unit in ("events", "plan_rows")
        and r.limit == 0.02
        and r.columns == columns
        and math.isclose(r.units, node[r.unit], rel_tol=1e-12, abs_tol=1e-12),
        "width or units",
    )
    excess = columns / r.units / 0.02 if r.units else math.inf
    past = excess > 1 + 1e-9
    _require(item.past == past, "past limit")
    return {
        "plan": arm,
        "visit": t,
        "horizon": k,
        "fitted_horizon": item.horizon,
        "role": item.role,
        "cause": item.cause,
        "cause_index": 0,
        "shared": False,
        "unit": r.unit,
        "columns": columns,
        "units": float(r.units),
        "limit": r.limit,
        "lower_bound": False,
        "unread": None,
        "excess": float(excess) if r.units else "infinite",
        "past": bool(past),
    }


def _catalog(frame: pd.DataFrame, widths: Any, side: str) -> tuple[list[Record], list[Record]]:
    """All fitted nodes and every read ratio, indexed once per draw."""
    _require(widths.row == ROW and not widths.refits and widths.widths.unread is None, "width log")
    nodes, ratios = [], []
    for label in ARMS:
        for k in range(1, 4):
            (fit,) = widths.contributors[f"risk_regimen[{label} @ t={k}]"]
            _require((fit.regimen.label, fit.horizon) == (label, k), "level")
            own = _nodes(frame, fit)
            nodes.extend(own)
            items = widths.widths.read((label,), (None,), k)
            expected = {
                (n["visit"], unit)
                for n in own
                if not n["reason"]
                for unit in ("plan_rows", "events")
            }
            _require(
                len(items) == len(expected)
                and {(a.visit, a.ratio.unit) for a in items} == expected,
                "missing, duplicate or constant regression",
            )
            ratios.extend(_ratio(item, own[item.visit - 1], side) for item in items)
    _require(len(widths.widths.ratios) == len(ratios), "orphan ratios")
    return nodes, ratios
