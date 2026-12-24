"""Read the original F18 fit and replays, including support before label precedence."""

import hashlib
import math
from unittest.mock import patch

import numpy as np

from tests.studies import sparse_arm_support as s


def _component(h, weights):
    from cleverly.estimators import _arm_leverage as al

    piece = al._piece(h, weights, None, None)
    if not np.isfinite([piece.rows, piece.count, piece.leverage, piece.leverage_square]).all():
        raise ValueError("nonfinite sparse component")
    return {"count": float(piece.rows), "concentrated": bool(piece.concentrated)}


def _metrics(value, columns, w, ref):
    """Scatter pooled weights in input order on both versions of the library."""
    from cleverly.estimators import _arm_leverage as al

    out = {}
    arms = range(value.mean.shape[1])
    for a in arms:
        own = columns == a
        marginal = _component(w[own] / value.mean[own, a], w[own])
        out[f"mean:{a}"] = marginal | {"sparse": marginal["count"] < al.estimand_floor("ey", False)}
        out[f"flat:{a}"] = _component(w[own], w[own])
        for b in arms:
            if a == b or ref not in (a, b):
                continue
            h = w.copy()
            h[own] = w[own] / value.conditional[own, a] * value.conditional[own, b]
            label = float(al._share(h[own | (columns == b)]))
            if not math.isfinite(label):
                raise ValueError("nonfinite sparse pair")
            floor = al.estimand_floor("att" if ref == a else "atc", False)
            out[f"pair:{a}:{b}"] = _component(h[own], w[own]) | {
                "label_count": label,
                "sparse": label < floor,
            }
    return out


def _references(args, kwargs, actual):
    from cleverly.estimators import _propensity_calibration as cal

    raw, _, _, columns, w, reference, minimum = args
    if minimum != 20 or kwargs["cluster"] is not None or kwargs["strata"] is not None:
        raise ValueError("unexpected sparse calibration")
    result = {}
    for ref in range(raw.shape[1]):
        v = (
            actual
            if ref == reference
            else cal.variance_mechanism(*args[:5], ref, minimum, **kwargs)
        )
        result[str(ref)] = {
            "encoded": [hashlib.sha256(a.tobytes()).hexdigest() for a in (v.mean, v.conditional)],
            "counts": _metrics(v, columns, w, ref),
        }
    return result


def evaluate(key):
    """Keep the study's error stamp for fit failures. Never swallow errors in our audit."""
    probe = s.Probe()
    # Probe.installed shadows the driver's tmle.arm_counts. Route through its trace.
    probe.arm_counts = probe.tmle.arm_counts
    original = probe.tmle.variance_mechanism
    calls = []
    fit = s.laws.fit
    fitted = []
    fit_error = None

    def observe(*args, **kw):
        value = original(*args, **kw)
        calls.append((args, kw, value))
        return value

    def remember(*args, **kw):
        nonlocal fit_error
        try:
            result = fit(*args, **kw)
        except Exception as error:
            fit_error = error
            raise
        fitted.append(result)
        return result

    cell = s.BY_NAME[key.route]
    with (
        patch.object(probe.tmle, "variance_mechanism", observe),
        patch.object(s.laws, "fit", remember),
    ):
        try:
            rows = s.one_rep(cell, key.replicate, probe)
        except Exception as error:
            # Stamp only the very exception that escaped the estimator. Setup,
            # replay and cleanup failures must propagate to the driver.
            if error is not fit_error:
                raise
            return {"error": f"{type(error).__name__}: {str(error)[:300]}"}
    if not calls or len(fitted) != 1:
        raise ValueError("missing sparse variance or fit")
    raw, _, _ = probe.call()
    for est in cell.estimands:
        rows[est]["status"] = fitted[0][est].inference
        rows[est]["raw_status"] = raw[est].inference
    return {"error": "", "rows": rows, "references": [_references(*c) for c in calls]}


def _check_row(cell, est, row):
    if row["parity"] != 0:
        raise ValueError("interval replay failure")
    if not all(math.isfinite(row[k]) for k in ("c_lab", "c_fac", "r_fac", "psi", "truth")):
        raise ValueError("nonfinite sparse reading")
    z = {name: np.array([row[name]]) for name in s.FIELDS}
    if s.two_part_safety(cell, est, z)["mismatches"]:
        raise ValueError("two-part sparse safety failure")
    if s.supported(z)[0] and not np.isfinite([row["lo"], row["hi"]]).all():
        raise ValueError("nonfinite supported interval")


def check(pair):
    cell = s.BY_NAME[pair.key.route]
    a, b = pair.before, pair.head
    if a["error"] or b["error"]:
        if a["error"] != b["error"] or pair.key.payload["witness"]:
            raise ValueError("changed sparse error or failed witness")
        return
    for x, y in zip(a["references"], b["references"], strict=True):
        if not x or x.keys() != y.keys():
            raise ValueError("missing sparse reference")
        for ref in x:
            old, new = x[ref]["counts"], y[ref]["counts"]
            if old.keys() != new.keys():
                raise ValueError("missing sparse orientation")
            for name, value in old.items():
                for field in ("sparse", "concentrated"):
                    if value.get(field) != new[name].get(field):
                        raise ValueError(f"support change at {ref}/{name}/{field}")
    for est in cell.estimands:
        left, right = a["rows"][est], b["rows"][est]
        for row in (left, right):
            _check_row(cell, est, row)
        if left["psi"] != right["psi"] or left["truth"] != right["truth"]:
            raise ValueError("sparse point or truth change")
        for name in ("sup", "lab", "raw_ic", "outranked", "status", "raw_status"):
            if left[name] != right[name]:
                raise ValueError(f"sparse support or precedence change: {name}")
        if s._diff([left["concentrated"]], [right["concentrated"]]) != 0:
            raise ValueError("sparse concentration change")
