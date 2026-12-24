"""Trace actual variance calls, replay fixed candidates and audit consumed arms."""

from __future__ import annotations

from contextlib import contextmanager
from inspect import signature
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cleverly.estimators import _propensity_calibration as cal
from tests.diagnostics.x315_block_noise.mechanism import Inputs, check_guard, guard, tmle
from tests.diagnostics.x315_block_noise.mechanism_blocks import membership
from tests.diagnostics.x315_block_noise.mechanism_support import audit, eligible, support
from tests.studies import sparse_arm_support as s

from .fits_laws import require, same

COMPONENTS = {
    "ate": ("mean:1", "mean:0"),
    "ey1": ("mean:1",),
    "ey0": ("mean:0",),
    "att": ("pair:0:1",),
    "atc": ("pair:1:0",),
    **{s.A3E[j]: (f"mean:{j}",) for j in range(3)},
    **{s.A3E[j + 2]: (f"mean:{j}", "mean:0") for j in (1, 2)},
    **{s.A3_ATT[j - 1]: (f"pair:0:{j}",) for j in (1, 2)},
}


def check_signature():
    require(tmle.variance_mechanism is cal.variance_mechanism, "unrestored variance intervention")
    params = signature(tmle.variance_mechanism).parameters
    require(
        tuple(params)
        == (
            "raw",
            "mean_shape",
            "conditional_shape",
            "treatment_columns",
            "weights",
            "reference",
            "k_min",
            "auto_bound",
            "cluster",
            "mean_bounds",
            "conditional_bounds",
            "strata",
            "guard",
        )
        and params["guard"].default is False,
        "variance signature",
    )


@contextmanager
def intervention(version):
    """The fit receives its own call, including a separate call when arrays coincide."""
    check_signature()
    calls = []
    original = tmle.variance_mechanism
    encode = cal._encode

    def observe(raw, mean, conditional, columns, w, ref, k, *, guard, **options):
        x = Inputs(raw, mean, conditional, columns, w, ref, options)
        encoded = []

        def save(*args, **kw):
            v = encode(*args, **kw)
            encoded.append(v)
            return v

        with patch.object(cal, "_encode", save):
            if version == "guarded":
                out = original(raw, mean, conditional, columns, w, ref, k, guard=guard, **options)
                # First and second encodings are the actual-reference candidates.
                branch = "20" if out is encoded[0] else "160"
                require(out is encoded[int(branch == "160")], "unknown selected candidate")
            else:
                require(version in ("20", "160"), "M1 calibrated")
                branch = version
                out = original(raw, mean, conditional, columns, w, ref, int(version), **options)
        calls.append((x, k, guard, out, branch))
        return out

    with patch.object(tmle, "variance_mechanism", observe):
        yield calls
    check_signature()


def equal_mechanism(a, b):
    for field in ("mean", "conditional", "max_weight_ratio"):
        same(getattr(a, field), getattr(b, field), field)


def check_curve(group, observed, v, columns, w):
    """Check the actual curve input, independently of the stored count copy."""
    k = v.mean.shape[1]
    expected = []
    if group == "mean":
        expected = [(columns == a) / v.mean[:, a] for a in range(k)]
    else:
        require(group in ("att", "atc"), "unexpected target group")
        for j in range(1, k):
            a, b, sign = (0, j, -1.0) if group == "att" else (j, 0, 1.0)
            own, flat = columns == a, columns == b
            term = np.zeros(len(w))
            term[own] = sign * v.conditional[own, b] / v.conditional[own, a]
            term[flat] = -sign
            expected.append(term / np.average(flat, weights=w))
    same(observed, np.column_stack(expected), "actual " + group + " curve")


@contextmanager
def curve_inputs():
    original = tmle.TMLE._variance_submodels
    groups = {}

    def observe(engine, data, nuisance, group, variance, *args, **kwargs):
        pair = original(engine, data, nuisance, group, variance, *args, **kwargs)
        check_curve(group, pair[0].observed, variance, data.treatment, data.weights)
        groups[group] = variance
        return pair

    with patch.object(tmle.TMLE, "_variance_submodels", observe):
        yield groups


def trace_fit(result, probe, calls, law, version, groups):
    data = result.data
    config = result.config
    prop = result.nuisance.propensity
    require(len(result.repeats) == 1 and len(probe.count_calls) == 1, "unexpected repeats")
    require(
        (data.cluster is not None) == (law == 15) and config.cross_fit == (law <= 15), "fit route"
    )
    stored = tmle._stored_variance(result.repeats[0].fluctuations)
    counted = probe.count_calls[0][-1]["variance"]
    require(
        config.reference_arm == 0
        and config.alpha_sig == 0.05
        and not config.cv_evaluation
        and config.targeting_scheme == "pooled",
        "reference, level or targeting scheme",
    )
    if version == "M1":
        require(not groups, "M1 calibrated submodel")
        require(not calls and stored is None and counted is None, "M1 count/curve intervention")
        return "20", None, None
    require(bool(calls) and stored is not None and counted is not None, "missing calibrated path")
    expected_groups = {17: {"att"}, 22: {"att", "atc"}}.get(law, {"mean"})
    require(groups.keys() == expected_groups, "actual calibrated groups")
    for group, variance in groups.items():
        equal_mechanism(variance, stored)
        equal_mechanism(variance, result.repeats[0].fluctuations[group].variance_mechanism)
    expected = law > 15
    require(
        eligible(SimpleNamespace(cross_fit=config.cross_fit, repeats=len(result.repeats)), data)
        == expected,
        "route eligibility",
    )
    for x, k, enabled, out, branch in calls:
        require(k == 20 and enabled == expected and branch == calls[0][-1], "guard call")
        require(x.reference == 0 and x.options["strata"] is None, "reference or strata")
        np.testing.assert_array_equal(x.options["cluster"], data.cluster)
        np.testing.assert_array_equal(x.columns, prop.columns_for(data.treatment))
        same(x.raw, prop.values, "ranking")
        same(x.weights, data.weights, "weights")
        for shape, bound, name, att in (
            (x.mean, config.g_bounds, "mean_bounds", False),
            (x.conditional, config.g_bounds_conditional, "conditional_bounds", True),
        ):
            auto = tmle.resolve_g_bounds("auto", data.effective_n, for_att=att)
            require(tuple(bound) == auto and x.options[name] is None, "auto bounds")
            same(shape, prop.bounded(bound), name)
        same(x.options["auto_bound"], config.g_bounds[0], "auto scale")
        equal_mechanism(out, stored)
        equal_mechanism(out, counted)
        if law <= 15:
            require(branch == "20", "cross-fit guard")
            equal_mechanism(out, x.version(20))
    return calls[0][-1], calls[0][0], stored


def keys(k):
    return {f"mean:{a}" for a in range(k)} | {f"pair:{a}:{b}" for a, b in permutations(range(k), 2)}


def check_inventory(blocks, counts, k):
    require(blocks.keys() == keys(k), "missing block or pair")
    expected = {f"mean:{a}" for a in range(k)} | {
        f"ref:{r}:pair:{a}:{b}" for a, b in permutations(range(k), 2) for r in (a, b)
    }
    require(
        counts.keys() == {"20", "160"} and all(v.keys() == expected for v in counts.values()),
        "missing support pair",
    )


def reconstruct(x, sample, branch, observed):
    """All marginal levels, ordered pairs, and *each* possible reference."""
    arms = x.raw.shape[1]
    blocks = {
        str(k): {key: (level, p, q) for key, level, p, q in x.components(k, sample.p, sample.p)}
        for k in (20, 160)
    }
    counts = {"20": {}, "160": {}}
    versions = {}
    for ref in range(arms):
        for minimum, values in counts.items():
            v = x.version(int(minimum), ref)
            if ref == x.reference:
                versions[minimum] = v
            actual = support(v, x.columns, x.weights, ref)
            require(actual == audit(v, x.columns, x.weights, ref), "independent support flags")
            values.update(actual)
            for key, (level, _, _) in blocks[minimum].items():
                if key.startswith("mean:"):
                    a = int(key[-1])
                    same(level.calibrated(level.indicator), v.mean[:, a], key)
                else:
                    _, a, b = key.split(":")
                    a, b = int(a), int(b)
                    if ref in (a, b):
                        own = x.columns == a
                        share = level.calibrated(level.indicator)[level.carriers]
                        same(1 / share - 1, v.conditional[own, b] / v.conditional[own, a], key)
    for by_key in blocks.values():
        check_inventory(by_key, counts, arms)
    base = blocks["20"]
    reason = guard(base, counts)
    require(branch == ("20" if reason else "160"), "selection mismatch")
    check_guard(base, counts, branch)
    equal_mechanism(observed, versions[branch])
    screens = {}
    for name, (block, _, _) in base.items():
        mass = block.total(block.w)
        carrier = block.total(block.indicator * block.w)
        screens[name] = {
            "positive": int(block.carriers.sum()),
            "mass": mass.tolist(),
            "carrier_mass": carrier.tolist(),
            "positive_per_level": block.total(block.carriers).tolist(),
            "threshold": float((block.w * block.indicator).sum() / block.w.sum() / 8),
            "reason": block.screen(),
        }
    separated = False
    if sample.law == 16:
        block = base["mean:1"][0]
        high = sample.frame.v.to_numpy() == 1
        separated = bool(np.any((block.total(high) == 0) & (block.total(~high) > 0)))
        require(not separated or branch == "20", "separated low block escaped protection")
    return (
        {
            "reason": reason,
            "screens": screens,
            "counts": counts,
            "separated_low": separated,
            "eligible": all(item["reason"] is None for item in screens.values()),
        },
        blocks,
        versions,
    )


def consumed(name, v, columns, w, mask):
    """Observed carrier rows only. Odds use encoded columns on their original rows."""
    parts = name.split(":")
    a = int(parts[1])
    own = (columns == a) & (w > 0)
    np.testing.assert_array_equal(mask, own)
    if name.startswith("mean:"):
        return w[own] / v.mean[own, a]
    b = int(parts[2])
    return w[own] / v.conditional[own, a] * v.conditional[own, b]


def movement(target, changes):
    return {
        field: any(changes[c][field] for c in COMPONENTS[target])
        for field in ("membership_changed", "weight_changed")
    }


def differences(x, blocks, v20, used, branch, targets):
    changes = {}
    for key in {c for t in targets for c in COMPONENTS[t]}:
        left, right = blocks["20"][key][0], blocks[branch][key][0]
        # Pair arrays have a fixed, strictly increasing mapping to original ids.
        mask = np.ones(x.columns.size, bool)
        if key.startswith("pair:"):
            mask = np.isin(x.columns, [int(a) for a in key.split(":")[1:]])
        np.testing.assert_array_equal(left.carriers, right.carriers)
        mask[mask] = left.carriers
        a, b = (consumed(key, v, x.columns, x.weights, mask) for v in (v20, used))
        changes[key] = {
            "membership_changed": membership(left.ids, left.carriers)
            != membership(right.ids, right.carriers),
            "weight_changed": not np.allclose(b, a, atol=1e-10, rtol=1e-9),
            "max_abs": float(np.max(abs(a - b))),
            "positive": int(mask.sum()),
        }
    return changes
