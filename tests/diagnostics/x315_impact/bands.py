"""X315 simultaneous bands and adaptive trial naive pooled control."""

from collections import Counter
from dataclasses import asdict
from functools import partial
from importlib import import_module
from unittest.mock import patch

import numpy as np

from cleverly.study import IdentifiedEffect
from tests.studies.evidence import replication as rep
from tests.studies.evidence import simultaneous

from .interface import Key
from .ordinary import _estimate, _fingerprint, _state
from .property_reader import _exact

STUDIES = {
    "default_bands": ("default_band_properties", 20263601),
    "band_t_reference": ("band_t_reference_properties", 20263621),
    "adaptive_tmle_trial": ("adaptive_tmle_trial", 20290311),
}
ORDINARY = "ordinary_binary"
TRIAL = "a1b"
K1 = "k1_naive_pooled"


def build(registration):
    name, seed = STUDIES[registration]
    module = import_module(f"tests.studies.{name}")
    if module.STUDY.seed != seed or module.STUDY.artifacts.name != registration:
        raise ValueError("wrong band or trial registration")
    return Probe(module, registration)


def _keys(module, registration):
    study = module.STUDY
    if registration == "adaptive_tmle_trial":
        if study.n_of(TRIAL) != 4000 or module.CELLS[TRIAL].controls != ("comparator", "k1"):
            raise ValueError("changed a1b design")
        return {
            TRIAL: [
                Key(
                    TRIAL,
                    i,
                    {
                        "n": 4000,
                        "requested": study.replicates,
                        "sample_seed": module.replicate_seed(study, TRIAL, i),
                        "fit_seed": module.stream_seed(study, "fold_partition", TRIAL, i),
                    },
                )
                for i in range(min(240, study.replicates))
            ]
        }
    t = registration == "band_t_reference"
    labels = [ORDINARY] if t else [ORDINARY, "weighted", "learned_weighted"]
    streams = {label: [] for label in labels}
    for (item,) in module.payloads(labels) if t else module._payloads():
        label, i = item[:2]
        if label not in streams or len(streams[label]) >= 240:
            continue
        n = module.CELL_BY_LABEL[label].n if t else item[2]
        if i != len(streams[label]) or n != (1000 if label == ORDINARY else 2000):
            raise ValueError("changed band stream")
        streams[label].append(
            Key(
                label,
                i,
                {
                    "item": list(item),
                    "n": n,
                    "sample_seed": item[-1],
                    "requested": item[-2],
                    "fit_seed": 0,
                    "cells": [name.split("/")[1] for name in module._cells_of((item,))],
                },
            )
        )
    if any(len(stream) != 240 for stream in streams.values()):
        raise ValueError("incomplete registered band streams")
    return streams


def _bands(module, key, t):
    item = (tuple(key.payload["item"]),)
    drawn = module._draw(item)
    outcome = {"sample": _fingerprint(drawn[0]), "fits": {}, "band": None}
    outcome["witness"] = float(module.PROPERTY_WITNESS.statistic(drawn))
    field = "fit_cell" if t else "_fit_sample"
    original = getattr(module, field)

    def capture(*args, **kwargs):
        result, truth = original(*args, **kwargs)
        outcome["truth"] = truth
        outcome["fits"] = {name: _estimate(e) for name, e in result.estimates.items()}
        curves = np.column_stack([e.influence_curve for e in result.estimates.values()])
        outcome["order"] = list(result.estimates)
        outcome["curve_covariance"] = np.atleast_2d(np.cov(curves, rowvar=False)).tolist()
        band = result.simultaneous
        if band is not None:
            outcome["band"] = {
                "critical": band.critical_value,
                "support": band.support.label,
                "shown": True,
                "scales": band.scales,
                "limits": {name: list(bounds) for name, bounds in band.bands.items()},
            }
        return result, truth

    at = 0 if t else None
    worker = module.fit_replication if t else module._fit_replication
    plan = rep._Plan(
        rep._PropertyFit(worker, at, module._cells_of, frozenset()),
        lambda _: drawn,
        None,
        rep._PropertyRowCheck(at, None),
        "properties",
        module.STUDY.implementation,
        None,
        rep._Scenarios(module._cells_of, {}),
    )
    task = rep._Task(
        item, 0, key.replicate, module._cell_of(item), key.payload["sample_seed"] if t else None, ""
    )
    rebuild = simultaneous.simultaneous_bands

    def trace_band(*args, **kwargs):
        rebuilt = rebuild(*args, **kwargs)
        if kwargs.get("band_reference") == "t":
            outcome["t_band"] = {
                "support": rebuilt.support.label,
                "critical": rebuilt.critical_value,
                "critical_values": rebuilt.critical_values,
                "reference_df": rebuilt.reference_df,
                "limits": {name: list(bounds) for name, bounds in rebuilt.bands.items()},
            }
        return rebuilt

    with (
        patch.object(module, field, capture),
        patch.object(simultaneous, "simultaneous_bands", trace_band),
    ):
        value, failure = rep._fit(plan, task)
    if failure:
        return dict(outcome, failure=failure, rows=[])
    if t:
        value, diagnostics = value
        diagnostics.pop("read_seconds")
        outcome["diagnostics"] = diagnostics
        if outcome["band"] is not None:
            outcome["t_band"]["shown"] = not bool(diagnostics["constant_cells"])
    return dict(outcome, failure=None, rows=value)


def _trial(module, key):
    # Run the full host. K1 and its trial-only comparator are absent if the
    # adaptive fit failed, and a failed point fit costs the same primary row.
    study = module.STUDY
    item = (TRIAL, key.replicate, key.payload["n"])
    frame = module._sample(study, item)
    outcome = {"sample": _fingerprint(frame), "fits": {}, "band": None}
    original = module.laws.fit_point
    estimate = IdentifiedEffect.estimate

    def point(*args, **kwargs):
        name = "trial_only" if kwargs.get("trial_only") else K1

        def observe(*args, **kwargs):
            result = estimate(*args, **kwargs)
            outcome["fits"][name] = _estimate(result["ate"])
            return result

        with patch.object(IdentifiedEffect, "estimate", observe):
            return original(*args, **kwargs)

    plan = rep._Plan(
        partial(module._primary, study),
        lambda _: frame,
        None,
        rep._RowCheck(None),
        "primary",
        study.implementation,
        None,
    )
    task = rep._Task(item, 0, key.replicate, TRIAL, key.payload["sample_seed"], "")
    with patch.object(module.laws, "fit_point", point):
        rows, failure = rep._fit(plan, task)
    if failure:
        return dict(outcome, failure=failure, rows=[])
    if set(outcome["fits"]) != {"trial_only", K1}:
        raise ValueError("missing point support")
    (row,) = rows
    for field in ("cell_seconds", "fit_seconds", "truth_seconds"):
        row.pop(field)
    if not all(
        np.isfinite(row[k])
        for k in (
            "control_estimate",
            "control_std_error",
            "control_truth",
            "control_ci_lower",
            "control_ci_upper",
            "comparator_estimate",
        )
    ):
        raise ValueError("nonfinite required a1b control")
    row["host_covered"] = row["covered"]
    row["cell"] = K1
    row["covered"] = int(row["control_ci_lower"] <= row["control_truth"] <= row["control_ci_upper"])
    return dict(outcome, failure=None, rows=[row])


def _members(side):
    members = dict(side["fits"])
    for name in ("band", "t_band"):
        if side.get(name):
            members[name] = side[name]
    return members


def transitions(pairs):
    out = {}
    for name in sorted({k for p in pairs for side in (p.before, p.head) for k in _members(side)}):
        values = [(_members(p.before).get(name, {}), _members(p.head).get(name, {})) for p in pairs]
        states = Counter(f"{_state(a)}->{_state(b)}" for a, b in values)
        out[name] = {"states": dict(states)}
        for label, predicate in (
            ("supported", lambda x: x.get("support") == "supported"),
            ("shown", lambda x: bool(x.get("shown"))),
        ):
            for direction, x, y in (("gain", 0, 1), ("drop", 1, 0)):
                count = sum(not predicate(v[x]) and predicate(v[y]) for v in values)
                out[name][f"{label}_{direction}"] = _exact(count, len(values), 0.99)
    return out


def check_prefix(prefix, pair):
    """Replay each route from its own key zero, including journalled pairs."""
    i = pair.key.replicate
    if i >= rep.SYSTEMATIC_PREFIX:
        return
    for side in ("before", "head"):
        key = side, pair.key.route
        if i == 0:
            prefix[key] = {}
        losses = prefix.setdefault(key, {})
        failure = getattr(pair, side)["failure"]
        if failure:
            losses[i] = failure
        if len(losses) == rep.SYSTEMATIC_PREFIX:
            raise rep.SystematicFailure(
                f"{side}: first {rep.SYSTEMATIC_PREFIX} replicates of {pair.key.route} failed; "
                f"first: {losses[0]['message']}"
            )


class Probe:
    def __init__(self, module, registration):
        self.module = module
        self.study = module.STUDY
        self.trial = registration == "adaptive_tmle_trial"
        self.t = registration == "band_t_reference"
        self.streams = _keys(module, registration)
        self._prefix = {}

    def rounds(self):
        yield from zip(*self.streams.values(), strict=True)

    def evaluate(self, key):
        if key != self.streams[key.route][key.replicate]:
            raise ValueError("changed draw key")
        return _trial(self.module, key) if self.trial else _bands(self.module, key, self.t)

    def check(self, pair):
        check_prefix(self._prefix, pair)
        a, b = pair.before, pair.head
        if a["sample"] != b["sample"]:
            raise ValueError("sample mismatch")
        for name, right in _members(b).items():
            left = _members(a).get(name, {})
            if (right.get("support") == "supported" and left.get("support") != "supported") or (
                right.get("shown") and not left.get("shown")
            ):
                raise ValueError(f"{name} support promotion")
            if left and right and left.get("estimate") != right.get("estimate"):
                raise ValueError("point estimate moved")
        if not (a["failure"] or b["failure"]):
            if a.get("truth") != b.get("truth") or a["fits"].keys() != b["fits"].keys():
                raise ValueError("changed truths or estimands")
            if self.trial and any(
                a["rows"][0][k] != b["rows"][0][k]
                for k in (
                    "estimate",
                    "truth",
                    "comparator_estimate",
                    "control_estimate",
                    "control_truth",
                )
            ):
                raise ValueError("a1b paired point mismatch")

    def anchors(self):
        from .bands_reader import anchors

        self.reference = anchors(self)
        return {**self.reference, "streams": [asdict(s[0]) for s in self.streams.values()]}

    def preflight(self):
        from .bands_reader import registered

        return {} if self.trial else registered(self)

    def configure(self, preflight):
        self.tables = preflight

    def summarize(self, pairs):
        from .bands_reader import summarize

        return summarize(self, pairs)
