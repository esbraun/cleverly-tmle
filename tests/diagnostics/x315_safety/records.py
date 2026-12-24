"""Independent record validation at publication, resume and reaggregation."""

import json
import math
from functools import cache

from scipy.stats import norm, t

from cleverly._inference_status import SPARSE_ARM_STATUS, supplies_inference
from tests.diagnostics.x315_block_noise.mechanism_support import veto
from tests.diagnostics.x315_block_noise.records import Record, finite, parity, require
from tests.studies import sparse_arm_support as sparse

from .controls import check_pair, check_versions, versions
from .fits_guard import COMPONENTS, check_inventory
from .fits_laws import TRUTHS
from .seeds import TARGETS

CALIBRATION = ("ate", "ey1")
CHANGED = {21: ("ey[2.0]", "ate[2.0 vs 0.0]"), 22: ("att", "atc")}


@cache
def _critical(df):
    if df == "inf":
        return float(norm.ppf(0.975))
    require(finite(df) and df > 0, "df")
    return float(t.ppf(0.975, df))


def reading(law: int, target: str, row: Record) -> None:
    status = row["status"]
    require(finite(row["center"]) and row["truth"] == TRUTHS[law][target], "center/truth")
    require(
        row["sparse"] is (status == SPARSE_ARM_STATUS)
        and row["supplies_inference"] is supplies_inference(status),
        "status",
    )
    require(row["supported"] is (row["supplies_inference"] and not row["sparse"]), "support")
    require(row["outranks"] is sparse.outranks_sparse(status), "precedence")
    require(row["parity"] == 0.0 and finite(row["parity"]), "exact replay")
    for field in ("membership_changed", "weight_changed", "raw_inference"):
        require(type(row[field]) is bool, field)
    masked = row["raw_inference"] and finite(row["label_count"]) and finite(row["factor_count"])
    require(row["safety_mask"] is masked and row["safety_mismatch"] is False, "safety")
    if masked:
        require(type(row["concentrated"]) is bool, "actual concentration")
        below = row["label_count"] < (20 if law <= 15 else 160)
        rule = below or (hasattr(sparse, "label_exact") and row["concentrated"])
        require((row["sparse"] or row["outranks"]) if rule else not row["sparse"], "label rule")
    if law == 15:
        expected = row["expected_label"]
        applicable = row["raw_inference"] and expected is not None and not row["outranks"]
        require(
            row["label_mask"] is applicable and row["label_mismatch"] is False, "label comparison"
        )
        if applicable:
            require(expected is row["sparse"], "cluster label")
    if row["supplies_inference"]:
        require(masked and row["refusal"] is None, "inference")
        lo, hi = row["lower"], row["upper"]
        require(
            finite(lo) and finite(hi) and hi > lo and row["cover"] is (lo <= row["truth"] <= hi),
            "interval",
        )
        for field in ("h", "width", "critical", "se"):
            require(finite(row[field]) and row[field] > 0, field)
        q = _critical(row["df"])
        parity(row["critical"], q, "critical")
        parity(row["width"], hi - lo, "span")
        parity(row["h"], (hi - lo) / (2 * q), "h")
    else:
        require(
            all(row[k] is None for k in ("lower", "upper", "h", "cover")), "unavailable interval"
        )


def check_selection(law: int, guarded: Record) -> None:
    guard = guarded["guard"]
    counts = guard["counts"]
    screens = guard["screens"]
    check_inventory(screens, counts, 3 if law in (17, 21) else 2)
    eligible = not guard.get("undefined_rank", False)
    for row in screens.values():
        mass = row["mass"]
        carrier = row["carrier_mass"]
        positive = row["positive_per_level"]
        require(
            len(mass) == len(carrier) == len(positive) > 0 and sum(positive) == row["positive"],
            "carrier inventory",
        )
        passes = row["positive"] >= 160 and all(
            m > 0 and c > 0 and c / m >= row["threshold"]
            for m, c in zip(mass, carrier, strict=True)
        )
        require(passes is (row["reason"] is None), "guard screen")
        eligible &= passes
    require(eligible is guard["eligible"] is guarded["eligible"], "eligibility")
    use = eligible and veto(counts["20"], counts["160"]) is None
    require(use is (guarded["branch"] == "160") and use is (guard["reason"] is None), "branch veto")
    require(law != 16 or not guard["separated_low"] or not use, "low block")


def validate(law: int, i: int, draw: Record) -> None:
    check_versions(law, i, draw)
    guarded = draw["guarded"]
    branch = guarded["branch"]
    require(
        branch in ("20", "160") and (branch == "20" or (law >= 16 and guarded["eligible"])),
        "guard selection",
    )
    if law > 15:
        check_selection(law, guarded)
    for name, fit in draw.items():
        require(
            type(fit["calls"]) is int
            and (fit["calls"] == 0 if name in ("uncal", "M1") else fit["calls"] > 0),
            "variance calls",
        )
        require(fit["errors"] == [] and finite(fit["seconds"]) and fit["seconds"] >= 0, "fit error")
        require(
            type(fit["eligible"]) is bool and fit["nuisance"]["converged"] is True,
            "fit diagnostics",
        )
        if name in ("20", "160"):
            require(fit["branch"] == name, "intervention")
        expected = CALIBRATION if name in ("M1", "uncal") else TARGETS[law]
        require(set(fit["targets"]) == set(expected), "target inventory")
        for target, row in fit["targets"].items():
            reading(law, target, row)
            if law >= 16:
                parts = row["components"]
                require(set(parts) == set(COMPONENTS[target]), "consumed components")
                for field in ("membership_changed", "weight_changed"):
                    require(
                        all(c["positive"] > 0 and type(c[field]) is bool for c in parts.values())
                        and row[field] is any(c[field] for c in parts.values()),
                        field,
                    )
            g = guarded["targets"][target]
            check_pair(g, row)
            if name == "20":
                for field in ("supported", "status", "refusal"):
                    parity(g[field], row[field], field)
            if name == branch:
                for field in (
                    "status",
                    "refusal",
                    "supported",
                    "cover",
                    "lower",
                    "upper",
                    "se",
                    "df",
                    "critical",
                    "label_count",
                    "factor_count",
                    "concentrated",
                    "membership_changed",
                    "weight_changed",
                ):
                    parity(g[field], row[field], f"selected {field}")
            if name == "uncal" and g["h"] is not None:
                require(finite(g["shift"]) and g["shift"] > 0, "missing shift")
                parity(row["df"], g["df"], "uncal df")
                parity(row["width"], g["width"] / math.sqrt(g["shift"]), "uncal width")
                parity(row["lower"] + row["upper"], g["lower"] + g["upper"], "uncal midpoint")
    if branch == "20":
        for row in guarded["targets"].values():
            require(not row["membership_changed"] and not row["weight_changed"], "fallback changed")


def canonical(value):
    # Convert integer law keys before sorting and hashing the record.
    return json.loads(json.dumps(value, allow_nan=False, default=lambda x: x.item()))


def discrepancy(law: int, i: int, draw: Record) -> str | None:
    """Reconstruct the original discrepancy independently of the diagnostic result."""
    extra = law <= 15 and i >= 20
    original = {v: f for v, f in draw.items() if not (extra and v == "20")}
    reason = failure(law, i, original)
    check_versions(law, i, draw, failed=reason is not None)
    if extra and reason is not None:
        require(draw["20"]["diagnostic_for"] == reason, "diagnostic reason")
    return reason


def failure(law: int, i: int, draw: Record) -> str | None:
    # Canonical JSON sorts keys. Restore the declared order before resolving
    # simultaneous errors, keeping nested field order identical on replay.
    check_versions(law, i, draw)
    draw = {
        v: json.loads(json.dumps(draw[v], sort_keys=True, allow_nan=False))
        for v in versions(law, i, False)
    }
    for v, fit in draw.items():
        if fit["errors"]:
            return f"{v}: {fit['errors'][0]}"
    try:
        validate(law, i, draw)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None
