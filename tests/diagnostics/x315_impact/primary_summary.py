"""One primary summary per side, with the original readers and aligned resamples."""

from __future__ import annotations

import math
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import product
from unittest.mock import patch

import numpy as np
import pandas as pd

from tests.studies.evidence import comparison, failures, inference, performance, replication
from tests.studies.evidence.seeds import stream_seed

from . import primary_gates as gates


def _side(record, draws, reference):
    rows = pd.DataFrame([row for draw in draws for row in draw.get("rows", [])])
    lost = pd.DataFrame([draw["failure"] for draw in draws if "failure" in draw])
    if reference is not None:
        rows = pd.concat([rows, reference], ignore_index=True)
    failures.reconcile(rows, lost, record=record)
    # Capture the actual registered bootstrap arrays. Nothing extra is drawn.
    samples = {}

    def capture(arrays, statistics, **kw):
        seed = kw["seed"]
        if seed in samples:
            raise ValueError("duplicate primary bootstrap stream")
        # Also retain smooth location and scale shifts on the inference
        # scale. The location shift is the bias shift for these fixed truths.
        if "inference" in arrays:
            statistics = statistics | {
                "bias": lambda d: d["inference"].mean(axis=1),
                "empirical_sd": lambda d: d["inference"].std(axis=1, ddof=1),
                "mean_se": lambda d: d["std_error"].mean(axis=1),
            }
        samples[seed] = inference.bootstrap(arrays, statistics, **kw)
        return samples[seed]

    with (
        patch.object(performance, "bootstrap", capture),
        patch.object(comparison, "bootstrap", capture),
    ):
        perf = performance.independent_performance_tests(rows, record=record, n_jobs=1)
        accounting = failures.truth_accounting(rows, lost, record=record, n_jobs=1)
        perf = failures.correct_performance(perf, accounting)
        equiv = None
        paired_accounting = []
        shared_ratios = {}
        if reference is not None:
            equiv = comparison.equivalence(
                rows, performance.summarize(rows), perf, record=record, n_jobs=1
            )
            correction = failures.paired_accounting(rows, lost, record=record, n_jobs=1)
            equiv = failures.correct_paired(equiv, correction)
            paired_accounting = correction.to_dict("records")
            # The calibration excess compares ratios on the paired intersection.
            shared = rows.loc[
                rows.replicate.isin(
                    rows.loc[rows.implementation == record.implementation, "replicate"]
                )
            ]
            shared_ratios = (
                performance.summarize(shared)
                .set_index(["implementation", "estimand"])["se_ratio"]
                .to_dict()
            )
            equiv = equiv.set_index("estimand").to_dict("index")
    return {
        "truth": perf.loc[perf.implementation == record.implementation]
        .set_index("estimand")
        .to_dict("index"),
        "paired": equiv,
        "paired_accounting": paired_accounting,
        "shared_ratios": shared_ratios,
        "reference": perf.loc[perf.implementation == record.reference]
        .set_index("estimand")
        .to_dict("index"),
        "accounting": accounting.to_dict("records"),
        "samples": samples,
    }


def _uncertainty(a, b, seed, level):
    left, right = a["samples"][seed], b["samples"][seed]
    result = {}
    for stat in left:
        with np.errstate(invalid="ignore"):
            shift = right[stat] - left[stat]
        result[stat] = (
            asdict(inference.percentile_interval(shift, confidence_level=level))
            if np.isfinite(shift).all()
            else None
        )
    return result


def _switch(a, b, level):
    n = len(a)

    def rate(k):
        return {
            "count": k,
            "exact": asdict(inference.clopper_pearson(k, n, confidence_level=level)),
        }

    return {
        "before": sum(a),
        "head": sum(b),
        "overlap": sum(x and y for x, y in zip(a, b, strict=True)),
        "up": rate(sum(y and not x for x, y in zip(a, b, strict=True))),
        "down": rate(sum(x and not y for x, y in zip(a, b, strict=True))),
    }


def _states(draw, name):
    row = next((r for r in draw.get("rows", []) if r["estimand"] == name), None)
    status = draw["support"].get(name)
    if status is None and name.endswith(("_lower", "_upper")):
        status = draw["support"].get(name.rsplit("_", 1)[0])
    if row is not None and status is None:
        raise ValueError(f"no support reading for {name}")
    return {
        "lost": row is None,
        "hit": row is not None and bool(row["covered"]),
        "miss": row is not None and not row["covered"],
        "shown": bool(status and status["shown"]),
        "withheld": bool(status and not status["shown"]),
        "supported": bool(status and status["label"] == "supported"),
        "experimental": bool(status and status["label"] == "experimental"),
    }


def _counts(pairs, name, anchor, level):
    left, right = ([_states(getattr(p, side), name) for p in pairs] for side in ("before", "head"))
    switches = {k: _switch([x[k] for x in left], [x[k] for x in right], level) for k in left[0]}
    original = anchor["replicates"]
    # check() requires the same failed keys. Historical losses were zero.
    # Coverage in this schema includes plugin intervals even when withheld.
    hits = switches["hit"]
    translated = round(original * anchor["coverage"]) + Fraction(
        original * (hits["head"] - hits["before"]), len(pairs)
    )
    adjacent = []
    for k in sorted({math.floor(translated), math.ceil(translated)}):
        if 0 <= k <= original:
            interval = inference.clopper_pearson(k, original, confidence_level=level)
            adjacent.append(
                {
                    "hit": k,
                    "miss": original - k,
                    "lost": 0,
                    "exact": asdict(interval),
                    "coverage_valid": interval.low >= anchor["coverage_floor"],
                }
            )
    return {
        "attempted": len(pairs),
        "filled": len(pairs),
        "switches": switches,
        "full_hits": float(translated),
        "adjacent": adjacent,
    }


def _worst(a, b, name, anchor):
    """Zero historical losses make each historical worst-case slack its ordinary slack."""

    def slacks(side):
        return {
            r["leg"]: r["worst_case"]
            for r in side["accounting"]
            if r["estimand"] == name and r["leg"] != "failure bound"
        }

    left, right = slacks(a), slacks(b)
    legs = anchor["decision"]["legs"]
    base = {
        "bias": min(legs[k]["slack"] for k in ("bias_ci_lower", "bias_ci_upper")),
        "coverage": legs["coverage"]["slack"],
        "se ratio": min(legs[k]["slack"] for k in ("se_ratio_ci_lower", "se_ratio_ci_upper")),
    }
    return {k: base[k] + (right[k] - left[k]) for k in left}


def _paired_correction(reading, anchor, name, a, b):
    """Project both sets of accounting slacks and replay the original route choice."""
    if "decision" not in reading or not a["paired_accounting"]:
        return

    def rows(side):
        return {
            r["leg"]: r
            for r in side["paired_accounting"]
            if r["estimand"] == name and not r["leg"].endswith("failure bound")
        }

    left, right = rows(a), rows(b)
    legs = anchor["decision"]["legs"]
    base = {
        "similarity": min(legs[k]["slack"] for k in ("paired_ci_lower", "paired_ci_upper")),
        **{
            k: legs[k]["slack"]
            for k in ("rmse ratio", "coverage difference", "coverage superiority")
        },
    }
    if anchor["row"]["se_comparable"]:
        base["calibration excess"] = legs["calibration_excess_upper"]["slack"]
    if left.keys() != base.keys() or right.keys() != base.keys():
        raise ValueError("missing paired failure leg")
    projected = []
    for key, value in base.items():
        complete, worst = (
            value + (right[key][field] - left[key][field])
            for field in ("complete_case", "worst_case")
        )
        passed = (
            None
            if not math.isfinite(worst)
            else (worst > 0 if key == "coverage superiority" else worst >= 0)
        )
        projected.append(failures.Leg(key, complete, worst, "paired shift", passed))

    # The reader inspects only the signs of the slacks. Where unknown,
    # retain conclusions common to all possible signs, including strict superiority.
    def completions(leg):
        complete = (leg.complete_case,) if math.isfinite(leg.complete_case) else (-1.0, 1.0)
        return [
            replace(leg, complete_case=c, passed=passed)
            for c, passed in product(complete, gates.options(leg.passed))
        ]

    # Shared losses leave both projected failure counts at the registered zero.
    possible = {
        failures._paired_gate(0, 0, case)
        for case in product(*(completions(leg) for leg in projected))
    }
    decision = reading["decision"]
    outcomes = {
        failures.accounted_conclusion(
            route["comparison_conclusion"],
            equivalent=route["paired_similarity"] and route["subject_not_inferior"],
            gate=gate,
        )
        for route in gates.routes(decision["legs"], decision["subject_valid"])
        for gate in possible
    }
    decision["comparison_conclusion"] = gates.common(x[0] for x in outcomes)
    decision["passed"] = gates.common(x[1] for x in outcomes)
    reading["accounting"] = {
        "reason": gates.common(x[1] for x in possible),
        "passed": gates.common(x[0] for x in possible),
        "legs": [asdict(x) for x in projected],
    }


def _translate(anchor, a, b, names, reader, uncertainty):
    row = gates.projected(anchor["row"], a, b, names)
    result = {
        "before": a,
        "head": b,
        "shift_intervals": uncertainty,
        "translated": {k: row[k] for k in names},
        "nonlinear_uncertainty": "unresolved",
    }
    result["undefined"] = [k for k in names if not math.isfinite(row[k])]
    decision = reader(row)
    return result | {"decision": decision, "registered_pass": anchor["decision"]["passed"]}


def _status(reading):
    if "decision" not in reading:
        return
    if not reading["registered_pass"]:
        reading["status"] = "preserve registered red"
    elif reading["decision"]["passed"] is None:
        reading["status"] = "inconclusive: undefined binding endpoint"
    elif not reading["decision"]["passed"]:
        reading["status"] = "projected failure"
    else:
        reading["status"] = "no projected failure"


def _scenario(primary, scenario, pairs):
    study = primary.study
    level = study.margins.confidence_level
    record = replace(study, replicates=len(pairs))
    reference = None
    status = "no comparator"
    if study.reference:
        status = "pending: missing inputs or incompatible historical sample"
        if primary._compatible(pairs):
            historical = primary.reference.loc[(study.reference, scenario)].reset_index()
            reference = historical.loc[historical.replicate < len(pairs)].assign(
                implementation=study.reference, scenario=scenario
            )
            status = "matched"
    result = {"reference": status, "cells": {}}
    names = study.scenarios[scenario]
    for name in names:
        anchor = primary.cells[f"{scenario}/{name}"]
        result["cells"][name] = _counts(pairs, name, anchor["truth"]["row"], level)
    lost = sum("failure" in p.before for p in pairs)
    prefix = replication.SYSTEMATIC_PREFIX
    if len(pairs) >= prefix and all("failure" in p.before for p in pairs[:prefix]):
        raise replication.SystematicFailure(f"systematic primary losses in {scenario}")
    if len(pairs) - lost < 2:
        return result | {"status": "inconclusive: fewer than two successful draws"}
    a, b = (
        _side(record, [getattr(p, side) for p in pairs], reference) for side in ("before", "head")
    )
    result["accounting"] = {"before": a["accounting"], "head": b["accounting"]}
    result["paired_accounting"] = {"before": a["paired_accounting"], "head": b["paired_accounting"]}
    for name in names:
        anchor = primary.cells[f"{scenario}/{name}"]
        cell = result["cells"][name]
        perf_seed = stream_seed(record, "performance", study.implementation, scenario, name)
        truth = cell["truth"] = _translate(
            anchor["truth"],
            a["truth"][name],
            b["truth"][name],
            gates.TRUTH,
            lambda r: gates.truth(r, study.margins.over_coverage_ceiling),
            _uncertainty(a, b, perf_seed, level),
        )
        worst = _worst(a, b, name, anchor["truth"])
        truth["worst_case_slacks"] = worst
        truth["failure_bound"] = gates.failure_leg(study, study.implementation, scenario, 0)
        truth["decision"]["passed"] = gates.require_all(
            [
                truth["decision"]["passed"],
                *(x >= 0 if math.isfinite(x) else None for x in worst.values()),
            ]
        )
        _status(truth)
        cell["review_count_conflict"] = not cell["adjacent"] or any(
            x["coverage_valid"] != truth["decision"]["coverage_valid"] for x in cell["adjacent"]
        )
        if reference is not None:
            seed = stream_seed(record, "equivalence", scenario, name)
            comparable = study.se_comparable(scenario, name)
            stats = _uncertainty(a, b, seed, level)
            if not comparable:
                stats.pop("calibration_excess")
            paired = cell["paired"] = _translate(
                anchor["paired"],
                a["paired"][name],
                b["paired"][name],
                gates.PAIRED + (gates.CALIBRATION if comparable else ()),
                lambda r, valid=truth["decision"]["passed"]: gates.paired(r, valid),
                stats,
            )
            paired["reference_truth"] = a["reference"][name]
            if comparable:
                paired["absolute_calibration_error"] = {
                    "before": abs(a["shared_ratios"][study.implementation, name] - 1),
                    "head": abs(b["shared_ratios"][study.implementation, name] - 1),
                    "reference": abs(a["shared_ratios"][study.reference, name] - 1),
                }
            _paired_correction(paired, anchor["paired"], name, a, b)
            _status(paired)
    return result


def summarize(primary, pairs):
    width = len(primary.scenarios)
    if not pairs or len(pairs) % width:
        raise ValueError("incomplete primary rounds")
    for i, pair in enumerate(pairs):
        if pair.key != primary.key(primary.scenarios[i % width], i // width):
            raise ValueError("misordered primary pairs")
        primary.check(pair)
    return {s: _scenario(primary, s, pairs[j::width]) for j, s in enumerate(primary.scenarios)}
