"""S's leverage replay, support and width readings on one pilot key."""

import math
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from scipy.stats import norm, t

from cleverly._inference_status import supplies_inference
from tests.studies import sparse_arm_support as s

from .fits_guard import COMPONENTS, movement, tmle
from .fits_laws import CELLS, TRUTHS, WEIGHTED, require, same


@contextmanager
def calibration_variances():
    """Observe the raw-propensity input before the correction, also on clusters."""
    original = tmle._calibration_records
    values = {}

    def record(before, after, variance):
        for target in before.keys() & after.keys():
            values[target] = (float(before[target].variance), float(after[target].variance))
        return original(before, after, variance)

    with patch.object(tmle, "_calibration_records", record):
        yield values


def expected_label(result, target):
    """X313 expected_label restricted to clustered means/ATE (unit weights)."""
    data = result.data
    cluster = np.unique(data.cluster, return_inverse=True)[1].reshape(-1)
    v = tmle._stored_variance(result.repeats[0].fluctuations)
    rows = []
    counts = []
    for name in COMPONENTS[target]:
        arm = int(name[-1])
        mask = data.treatment == arm
        h = 1 / v.mean[mask, arm]
        rows.append(float((h**2).sum() ** 2 / (h**4).sum()))
        mass = np.bincount(cluster[mask], weights=h * h)
        mass /= mass.sum()
        counts.append(float(1 / (mass @ mass)))
    return min(rows) < 20 or min(counts) < 2


def label_fields(law, target, result, raw, e, lab, fac):
    sparse, sup = map(bool, s._status(e))
    outranks = s.outranks_sparse(e.inference)
    ic = bool(supplies_inference(raw.inference))
    concentrated = bool(e.leverage.concentrated) if e.leverage is not None else None
    expected = expected_label(result, target) if law == 15 else None
    z = {
        name: np.array([value])
        for name, value in {
            "raw_ic": ic,
            "c_lab": lab,
            "c_fac": fac,
            "lab": sparse,
            "outranked": outranks,
            "concentrated": concentrated,
        }.items()
    }
    cell = WEIGHTED if law == 22 else s.BY_NAME[CELLS[law]]
    safety = s.safety(cell, target, z)
    mask = bool(safety["fits"])
    new_bad = mask and (
        ((lab < cell.floor(target) or concentrated) and not (sparse or outranks))
        or (lab >= cell.floor(target) and not concentrated and sparse)
    )
    label_mask = ic and expected is not None and not outranks
    return {
        "sparse": sparse,
        "supplies_inference": sup,
        "supported": sup and not sparse,
        "raw_inference": ic,
        "concentrated": concentrated,
        "outranks": outranks,
        "status": e.inference,
        "raw_status": raw.inference,
        "refusal": None if sup else e.inference,
        "safety_mask": mask,
        "safety_mismatch": bool(safety["mismatches"]),
        "two_part_mismatch": new_bad,
        "expected_label": expected,
        "label_mask": label_mask,
        "label_mismatch": label_mask and sparse != expected,
    }


def interval(lo, hi, truth, df):
    if lo is None or hi is None:
        return dict.fromkeys(("lower", "upper", "width", "critical", "h", "cover"))
    require(math.isfinite(lo) and math.isfinite(hi) and hi > lo, "invalid interval")
    critical = float(norm.ppf(0.975) if df == "inf" else t.ppf(0.975, df))
    return {
        "lower": lo,
        "upper": hi,
        "width": hi - lo,
        "critical": critical,
        "h": (hi - lo) / (2 * critical),
        "cover": bool(lo <= truth <= hi),
    }


def endpoints(e):
    lo, hi = s._ci(e)
    if not e.supplies_inference:
        require(math.isnan(lo) and math.isnan(hi), "unexpected inference")
        return None, None
    return lo, hi


def readings(law, targets, result, probe, calibration, changes, counts, version):
    raw, recorded, _ = probe.call()
    replay = probe.replay()
    out = {}
    for name in targets:
        e = result[name]
        old = raw[name]
        parity = s._diff(s._ci(e), s._ci(replay[name]))
        require(parity == 0, "S endpoint replay")
        lo, hi = endpoints(e)
        rlo, rhi = endpoints(old)
        truth = float(TRUTHS[law][name])
        df = (
            "inf" if e.effective_df is None or e.effective_df == math.inf else float(e.effective_df)
        )
        require(df == "inf" or (math.isfinite(df) and df > 0), "invalid df")
        lab, fac, carrier, varies = map(float, s.aggregate(recorded, name))
        require(np.isfinite([lab, fac, carrier]).all(), "missing counts")
        require(not old.supplies_inference or e.leverage is not None, "missing correction")
        if e.leverage is not None:
            same([lab, fac], [e.leverage.label_count, e.leverage.factor_count], "leverage counts")
        labels = label_fields(law, name, result, old, e, lab, fac)
        if counts:
            parts = [counts["ref:0:" + k if k.startswith("pair:") else k] for k in COMPONENTS[name]]
            same(lab, min(p["label_count"] for p in parts), "label K")
            same(carrier, min(p["carrier_count"] for p in parts), "carrier K")
            require(
                (lab < 160) == any(p["sparse"] for p in parts)
                and (
                    not labels["raw_inference"]
                    or labels["concentrated"]
                    == any(
                        p["carrier_concentrated"] or p.get("flat_concentrated", False)
                        for p in parts
                    )
                ),
                "consumed flags",
            )
        shift = None
        before = None
        if version == "M1":
            require(not calibration and e.propensity_calibration is None, "M1 did not bypass")
        else:
            shift = s._shift(e)
            before, after = calibration[name]
            require(
                np.isfinite([before, after, shift]).all() and min(before, after, shift) > 0,
                "calibration variance",
            )
            same(shift, after / before, "calibration shift")
        out[name] = {
            "center": float(e.psi),
            "truth": truth,
            "df": df,
            "parity": parity,
            "raw_lower": rlo,
            "raw_upper": rhi,
            "raw_se": float(old.std_error) if old.supplies_inference else None,
            "se": float(e.std_error) if e.supplies_inference else None,
            "correction": float(e.leverage.multiplier) if e.leverage is not None else None,
            "shift": shift,
            "uncalibrated_variance": before,
            "label_count": lab,
            "factor_count": fac,
            "carrier_count": carrier,
            "varies": bool(varies),
            "components": {c: changes[c] for c in COMPONENTS[name]},
            **movement(name, changes),
            **labels,
            **interval(lo, hi, truth, df),
        }
    return out


def uncal(row):
    """S derived interval retains the shipped correction, midpoint, label and df."""
    require(not np.isclose(row["shift"], 1, rtol=1e-9, atol=1e-10), "no-op shift")
    if row["lower"] is None:
        return row.copy()
    z = {
        key: np.array([row[field]])
        for key, field in (
            ("lo", "lower"),
            ("hi", "upper"),
            ("raw_lo", "raw_lower"),
            ("raw_hi", "raw_upper"),
            ("shift", "shift"),
            ("lab", "sparse"),
            ("sup", "supplies_inference"),
        )
    }
    values = s.derived(z)
    lo, hi = (float(values["uncal_" + key][0]) for key in ("lo", "hi"))
    return {
        **row,
        **interval(lo, hi, row["truth"], row["df"]),
        "se": row["se"] / math.sqrt(row["shift"]),
    }
