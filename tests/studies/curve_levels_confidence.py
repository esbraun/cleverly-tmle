"""X316 decision witnesses for the frozen publication and saved plugin intervals."""

import math
import re
from typing import Any

from scipy import stats

Record = dict[str, Any]
R = 1600
TARGET = "ate_regimen[arm2 vs arm0 @ t=3]"
ALPHA = 0.05
Q = float(stats.norm.ppf(1.0 - ALPHA / 2.0))
BITS = ("covered", "rejected")
INPUTS = ("truth", "estimate", "std_error")
META = {
    "property": "interval_calibration",
    "cell": "three_arm_t3__correctly_specified",
    "role": "positive",
    "n": 2000,
    "requested_replicates": 1600,
    "failed_replicates": 0,
}


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise ValueError(f"X316 confidence: {detail}")


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _validate(row: Record, index: int) -> None:
    metadata = {**META, "replicate": index}
    _require(row.keys() == {*metadata, *BITS, *INPUTS}, "replicate fields")
    for key, expected in metadata.items():
        _require(type(row[key]) is type(expected) and row[key] == expected, key)
    for key in BITS:
        _require(_finite(row[key]) and row[key] in (0, 1), key)
    for key in INPUTS:
        _require(_finite(row[key]), key)
    _require(row["std_error"] > 0, "positive SE")


def _interval(limits: list[float]) -> None:
    _require(len(limits) == 2 and all(map(_finite, limits)) and limits[0] <= limits[1], "limits")


def _publication(row: Record, archive: Record) -> Record:
    truth, d, se = (row[key] for key in INPUTS)
    limits = [d - Q * se, d + Q * se]
    _interval(limits)
    p = float(2.0 * stats.norm.sf(abs((d - 0.0) / se)))
    _require(_finite(p), "publication p")
    bits = {"covered": int(limits[0] <= truth <= limits[1]), "rejected": int(p < ALPHA)}
    for key in BITS:
        _require(bits[key] == archive[key], f"publication {key}")
    return {"row": row.copy(), "limits": limits, "p": p, **bits}


def _current(capture: Record) -> Record:
    row = capture["row"]
    numbers = []
    for stage in ("report", "repeat"):
        view = capture["views"][stage][TARGET]
        n = view["numbers"]
        _require(
            view["plans"] == [2, 0]
            and view["target"]
            == {"statistic": "difference", "visit": 3, "cause": 0, "regimens": ["2", "0"]}
            and view["kind"] == view["interval"] == "wald"
            and n["name"] == TARGET,
            f"{stage} target",
        )
        _require(
            _finite(n["psi"])
            and n["psi"] == row["estimate"]
            and _finite(n["se"])
            and n["se"] == row["std_error"]
            and n["alpha"] == ALPHA,
            f"{stage} scored numbers",
        )
        _interval(n["interval"])
        numbers.append(n)
    _require(numbers[0]["interval"] == numbers[1]["interval"], "report/repeat limits")
    low, high = numbers[0]["interval"]
    bits = {"covered": int(low <= row["truth"] <= high), "rejected": int(high < 0 or low > 0)}
    for key in BITS:
        _require(bits[key] == row[key], f"current {key}")
    return {"limits": [low, high], "p": None, "scale": None, **bits}


def check(capture: Record, original: Record) -> Record:
    """Compare to the pinned owner row, keeping the two decision rules distinct."""
    _require(capture["loss"] is None, "loss")
    index = original["replicate"]
    _require(type(index) is int and 0 <= index < R, "replicate")
    row = capture["row"]
    _validate(original, index)
    _validate(row, index)
    for key in INPUTS:
        _require(abs(row[key] - original[key]) <= 1e-9 * max(1, abs(original[key])), key)
    archive = _publication(original, original)
    publication = _publication(row, original)
    current = _current(capture)
    delta = {key: current[key] - publication[key] for key in BITS}
    crossings = {}
    for key, point in (("covered", row["truth"]), ("rejected", 0.0)):
        if not delta[key]:
            continue
        old, new = publication["limits"], current["limits"]
        # Require a change of membership on this side, even when Wald p
        # and the rounded endpoint would disagree at the decision boundary.
        _require((old[0] <= point <= old[1]) != (new[0] <= point <= new[1]), f"{key} crossing")
        i = 0 if max(old[0], new[0]) > point else 1
        crossings[key] = {
            "point": point,
            "endpoint": ("lower", "upper")[i],
            "direction": "up" if new[i] > old[i] else "down",
        }
    return {
        "archive": archive,
        "publication": publication,
        "current": current,
        "delta": delta,
        "crossings": crossings,
    }


def ledger(records: list[Record]) -> Record:
    """Keep both witnesses and smoke separately, counting each census ID once."""
    expected = [("smoke", i) for i in range(2)] + [("shard", i) for i in range(R)]
    _require([(r["phase"], r["index"]) for r in records] == expected, "ledger order")
    transitions = {key: dict.fromkeys(("00", "01", "10", "11"), 0) for key in BITS}
    states = tuple(transitions["covered"])
    joint = {before: dict.fromkeys(states, 0) for before in states}
    review = []
    for record in records:
        side = record["base"]
        head = record["head"]
        left, right = side["publication"]["row"], head["publication"]["row"]
        _require(
            side["archive"] == head["archive"]
            and side["current"] == head["current"]
            and left["estimate"] == right["estimate"]
            and left["std_error"] == right["std_error"]
            and abs(left["truth"] - right["truth"]) <= 1e-9 * max(1, abs(right["truth"])),
            "paired decisions",
        )
        i = record["index"]
        _require(type(i) is int and side["archive"]["row"]["replicate"] == i, "ledger ID")
        for key in ("base_sha256", "head_sha256"):
            _require(re.fullmatch("[0-9a-f]{64}", record[key]) is not None, key)
        if record["phase"] == "smoke":
            continue
        old, new = side["archive"], side["current"]
        for key in BITS:
            transitions[key][f"{old[key]}{new[key]}"] += 1
        joint[f"{old['covered']}{old['rejected']}"][f"{new['covered']}{new['rejected']}"] += 1
        if side["crossings"]:
            review.append(i)
    return {
        "schema": 1,
        "target": TARGET,
        "alpha": ALPHA,
        "null": 0.0,
        "q": Q,
        "interpretation": (
            "Review all changes against rejection-diagnosis.md. The bounded contrast is eligible "
            "for correlated MOVER under the documented conditions. Actual current scale and p "
            "are unavailable. No current calibration verdict."
        ),
        "records": records,
        "census": {
            "transitions_old_new": transitions,
            "joint_covered_rejected": joint,
            "review_ids": review,
        },
    }
