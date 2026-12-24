"""Process-local X315 development variants. Run only one fit at a time per worker."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from importlib import import_module
from itertools import permutations
from unittest.mock import patch

import numpy as np

from cleverly.estimators import _propensity_calibration as calibration

from .mechanism_blocks import Blocks, difference, membership
from .mechanism_blocks import selection as selection
from .mechanism_support import audit, eligible, support, veto

tmle = import_module("cleverly.estimators.tmle")


@dataclass
class Inputs:
    raw: np.ndarray
    mean: np.ndarray
    conditional: np.ndarray
    columns: np.ndarray
    weights: np.ndarray
    reference: int
    options: dict

    def version(self, k, ref=None):
        return calibration.variance_mechanism(
            self.raw,
            self.mean,
            self.conditional,
            self.columns,
            self.weights,
            self.reference if ref is None else ref,
            k,
            **self.options,
        )

    def components(self, k, p, q):
        arms = range(self.raw.shape[1])
        for a in arms:
            y = (self.columns == a).astype(float)
            _, ids = calibration.calibrate(self.raw[:, a], y, self.weights, k)
            yield (
                f"mean:{a}",
                Blocks(
                    self.raw[:, a],
                    self.mean[:, a],
                    y,
                    self.weights,
                    ids,
                    self.options["mean_bounds"],
                ),
                p[:, a],
                q[:, a],
            )
        for a, b in permutations(arms, 2):
            yield self.pair(a, b, k, p, q)

    def pair(self, a, b, k, p, q):
        rows = (self.columns == a) | (self.columns == b)
        w = self.weights[rows]
        y = (self.columns[rows] == a).astype(float)

        def share(matrix):
            return matrix[rows, a] / (matrix[rows, a] + matrix[rows, b])

        def truth(matrix):
            vals = np.full(len(w), np.nan)
            if self.raw.shape[1] == 2:
                vals[w > 0] = matrix[rows & (self.weights > 0), a]
            else:
                pair = matrix[rows & (self.weights > 0)]
                vals[w > 0] = pair[:, a] / (pair[:, a] + pair[:, b])
            return vals

        # This development decomposition presupposes defined raw pair scores.
        # Undefined fitted shares have a separate fixed baseline oracle in the unit tests.
        if np.any(self.raw[rows, a] + self.raw[rows, b] == 0):
            raise ValueError("development diagnostic requires defined raw pair ranks")
        score = share(self.raw)
        _, ids = calibration.calibrate(score, y, w, k)
        return (
            f"pair:{a}:{b}",
            Blocks(score, share(self.conditional), y, w, ids, self.options["conditional_bounds"]),
            truth(p),
            truth(q),
        )

    def compare(self):
        counts = {"20": {}, "160": {}}
        for ref in range(self.raw.shape[1]):
            for k, records in counts.items():
                v = self.version(int(k), ref)
                read = support(v, self.columns, self.weights, ref)
                if read != audit(v, self.columns, self.weights, ref):
                    raise ValueError("support audit failed")
                records.update(read)
        return counts


def guard(blocks, counts):
    for key, (level, _, _) in blocks.items():
        reason = level.screen()
        if reason:
            return reason + ":" + key
    return veto(counts["20"], counts["160"])


def check_guard(blocks, counts, branch):
    """Reconstruct the branch independently of the veto and screen helpers."""
    pool = True
    for level, _, _ in blocks.values():
        w, y = level.w, level.indicator
        mass = np.bincount(level.ids, weights=w)
        carriers = np.bincount(level.ids, weights=w * y)
        if (
            np.count_nonzero((w > 0) & (y == 1)) < 160
            or min(mass) <= 0
            or min(carriers) <= 0
            or np.any(carriers / mass < np.sum(w * y) / np.sum(w) / 8)
        ):
            pool = False
    for key, old in counts["20"].items():
        new = counts["160"][key]
        if None in old.values() or None in new.values():
            pool = False
        if any(
            old.get(f) != new.get(f)
            for f in ("sparse", "carrier_concentrated", "flat_concentrated")
        ):
            pool = False
    if branch != ("160" if pool else "20"):
        raise ValueError("guard audit failed")


def diagnose(x, variant, p, q, shipped):
    if variant == "raw":
        return None, {"branch": "raw", "reason": "raw", "changed": [], "diagnostics": {}}
    guarded = variant == "guarded"
    k = 20 if variant == "override20" or guarded else int(variant.lstrip("pq"))
    blocks = {key: (level, a, b) for key, level, a, b in x.components(k, p, q)}
    details = {}
    changed = []
    reason = "fixed"
    if guarded:
        candidate = {key: level for key, level, _, _ in x.components(160, p, q)}
        counts = x.compare()
        reason = guard(blocks, counts)
        k = 20 if reason else 160
        check_guard(blocks, counts, str(k))
        details["support"] = counts
        details["difference"] = {
            key: difference(level, candidate[key], a, b) for key, (level, a, b) in blocks.items()
        }
        if k == 160:
            for key, (level, a, b) in blocks.items():
                other = candidate[key]
                if membership(level.ids, level.carriers) != membership(other.ids, other.carriers):
                    changed.append(key)
                blocks[key] = (other, a, b)
            reason = "pooled" if changed else "no_change"
    result = shipped if variant == "20" else x.version(k)
    mean = result.mean.copy()
    summaries = {}
    for key, (level, a, b) in blocks.items():
        arm = key.startswith("mean:")
        z = level.indicator
        if arm:
            j = int(key.split(":")[1])
            np.testing.assert_allclose(level.calibrated(z), mean[:, j], atol=1e-10, rtol=1e-9)
            if variant.startswith(("p", "q")):
                z = a if variant.startswith("p") else b
                mean[:, j] = level.calibrated(z)
        else:
            _, i, j = key.split(":")
            i, j = int(i), int(j)
            if x.reference in (i, j):
                own = x.columns == i
                share = level.calibrated(z)[level.indicator == 1]
                np.testing.assert_allclose(
                    result.conditional[own, j] / result.conditional[own, i],
                    1 / share - 1,
                    atol=1e-10,
                    rtol=1e-9,
                )
        summaries[key] = level.summary(a, b, z)
    if variant.startswith(("p", "q")):
        largest = np.max(1 / mean[np.arange(len(mean)), x.columns])
        result = replace(
            result, mean=mean, max_weight_ratio=float(largest * x.options["auto_bound"])
        )
    details["components"] = summaries
    return result, {"branch": str(k), "reason": reason, "changed": changed, "diagnostics": details}


class Trace:
    raw: np.ndarray
    weights: np.ndarray
    reading = None

    def record(self):
        if self.reading is None:
            raise ValueError("missing variance path")
        return self.reading


@contextmanager
def override(variant, p, q):
    """Observe the real inner fit after the engine's own eligibility checks."""
    if variant not in (
        "raw",
        "20",
        "override20",
        "80",
        "160",
        "guarded",
        "p20",
        "q20",
        "p160",
        "q160",
    ):
        raise ValueError(variant)
    trace = Trace()
    original = tmle.TMLE._variance_mechanism
    shipped = tmle.variance_mechanism

    def observe(engine, data, *args, **kwargs):
        def apply(raw, mean, conditional, columns, w, ref, k, **options):
            if k != 20:
                raise ValueError("baseline minimum changed")
            # Keep the development variants anchored to fb2d39d7d9ed. Only diagnose()
            # may select a larger minimum here, even on a now-eligible production fit.
            options.pop("guard", None)
            if not eligible(engine, data):
                if variant == "guarded":
                    trace.raw, trace.weights = raw, w
                    trace.reading = {
                        "branch": "20",
                        "reason": "ineligible",
                        "changed": [],
                        "diagnostics": {},
                    }
                    return shipped(raw, mean, conditional, columns, w, ref, k, **options)
                raise ValueError("unexpected diagnostic route")
            x = Inputs(raw, mean, conditional, columns, w, ref, options)
            base = (
                shipped(raw, mean, conditional, columns, w, ref, k, **options)
                if variant == "20"
                else None
            )
            result, record = diagnose(x, variant, p, q, base)
            if trace.reading is not None and trace.reading != record:
                raise ValueError("inconsistent mechanism recomputation")
            trace.raw, trace.weights, trace.reading = raw, w, record
            return result

        with patch.object(tmle, "variance_mechanism", apply):
            return original(engine, data, *args, **kwargs)

    with patch.object(tmle.TMLE, "_variance_mechanism", observe):
        yield trace
