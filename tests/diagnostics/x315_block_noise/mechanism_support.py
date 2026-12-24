"""Support veto on the final encoded arrays, before inference status precedence."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from cleverly.estimators._arm_leverage import _estimand_blocks, _piece, _share, estimand_floor


def eligible(engine, data):
    return not (
        engine.cross_fit
        or engine.repeats != 1
        or data.cluster is not None
        or data.strata is not None
        or data.replicates is not None
        or data.delta_name is not None
        or data.treatment_delta_name is not None
        or data.has_missing_outcome
        or data.has_missing_treatment
    )


def _read(h, w):
    piece = _piece(h, w, None, None)
    count = _share(h)
    if not np.isfinite([count, piece.count, piece.leverage, piece.leverage_square]).all():
        return None, False
    return count, piece.concentrated


def _audit(h, w):
    # Independent calculation with the count path's operation order at the cutoffs.
    h2 = h * h
    fourth = np.sum(h2 * h2)
    clever = np.divide(h, w, out=np.zeros_like(h), where=w > 0)
    l = w * clever * clever
    q = w * w * clever * clever
    if not fourth or not l.sum() or not q.sum():
        return None, False
    l = l / l.sum()
    q = q / q.sum()
    a, b = np.sum(l * q), np.sum(l * l)
    count = float(h2.sum() ** 2 / fourth)
    if not np.isfinite([count, a, b]).all():
        return None, False
    return count, bool(1 - 2 * float(a) + float(b) < 0.5)


def _metrics(carrier, flat, pooled, read, floor):
    count, flag = read(*carrier)
    out = {"carrier_count": count, "carrier_concentrated": flag}
    if flat is not None:
        fc, ff = read(*flat)
        out.update(flat_count=fc, flat_concentrated=ff)
        count = read(*pooled)[0]
    out.update(label_count=count, sparse=count is None or count < floor)
    return out


def support(v, columns, w, ref):
    """Read the library's named blocks using column numbers as the arm labels."""
    n, k = v.mean.shape
    data = SimpleNamespace(
        n=n, treatment=columns, weights=w, arm_label=int, is_binary_treatment=k == 2
    )
    blocks = _estimand_blocks(
        data, v.mean, v.conditional, None, {j: j for j in range(k)}, ref, np.ones(n, bool)
    )
    result = {}
    for name, ((_, labels, signed), stem) in blocks.items():
        if stem not in ("ey", "att", "atc"):
            continue
        members = {
            kind.split(":")[0]: (int(arm), (h, w[mask])) for (mask, h), arm, _, kind in signed
        }
        if stem == "ey":
            a, carrier = members["arm"]
            key, flat, pooled = f"mean:{a}", None, None
        else:
            a, carrier = members[stem]
            b, flat = members["flat"]
            mask, h = labels[0]
            key, pooled = f"ref:{ref}:pair:{a}:{b}", (h, w[mask])
        result[key] = _metrics(carrier, flat, pooled, _read, estimand_floor(name, False))
    return result


def audit(v, columns, w, ref):
    """Scatter independently in original order. Never read a placeholder ratio."""
    out = {}
    for a in range(v.mean.shape[1]):
        own = columns == a
        out[f"mean:{a}"] = _metrics((w[own] / v.mean[own, a], w[own]), None, None, _audit, 160)
        for b in range(v.mean.shape[1]):
            if a == b or ref not in (a, b):
                continue
            flat = columns == b
            both = own | flat
            h = w.copy()
            h[own] = w[own] / v.conditional[own, a] * v.conditional[own, b]
            out[f"ref:{ref}:pair:{a}:{b}"] = _metrics(
                (h[own], w[own]), (w[flat], w[flat]), (h[both], w[both]), _audit, 160
            )
    return out


def veto(old, new):
    if not old or old.keys() != new.keys():
        raise ValueError("incomplete support comparison")
    for key, left in old.items():
        right = new[key]
        for field, value in left.items():
            if value is None or right[field] is None:
                return "degenerate:" + key
            if (field == "sparse" or field.endswith("_concentrated")) and value != right[field]:
                return field + ":" + key
    return None
