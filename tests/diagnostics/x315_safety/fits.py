"""One disjoint X315 safety key per worker. Never parallelize fits in one process."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from cleverly._inference_status import ARM_LEVERAGE_COUNT_FLOOR
from tests.studies import sparse_arm_support as s

from .fits_controls import b1, mutations
from .fits_guard import (
    COMPONENTS,
    check_signature,
    curve_inputs,
    differences,
    equal_mechanism,
    intervention,
    reconstruct,
    trace_fit,
)
from .fits_laws import TARGETS, check_truths, require, same, sample
from .fits_nuisance import diagnostics, fitted_models
from .fits_readings import calibration_variances, readings, uncal
from .records import canonical, failure


def check_design(*, include_b1=True):
    """Actual fixed B1 refits are reserved for launch and aggregation."""
    check_signature()
    s.check_pins()
    require(ARM_LEVERAGE_COUNT_FLOOR == 2, "concentration threshold")
    require(
        {**dict.fromkeys(range(11, 17), s.ID3), 17: s.A3_ATT, 21: s.A3E, 22: ("att", "atc")}
        == TARGETS,
        "S target ordering",
    )
    control = s.BY_NAME["M1_identity"]
    require(
        control.control == "M1"
        and control.estimands == s.EY1_ATE
        and control.pair == "scale_L0.0065_noid"
        and control.law == s.BY_NAME[control.pair].law,
        "M1 pairing",
    )
    mutations()
    return {
        "truths": check_truths(),
        "pins": s.library_pins(),
        "switches": s.library_switches(),
        "x313": hasattr(s, "label_exact"),
        "b1": b1() if include_b1 else None,
    }


def versions(law, i, smoke):
    names = ["guarded"]
    if smoke or i < 20 or law >= 16:
        names.append("20")
    if law >= 21:
        names.append("160")
    if law == 11:
        names.append("M1")
    if law == 15:
        names.append("uncal")
    return tuple(names)


def _one(sample, seed, version, stable, row):
    law = sample.law
    targets = s.EY1_ATE if version == "M1" else TARGETS[law]
    probe = s.Probe()
    with (
        probe.installed(),
        intervention(version) as calls,
        curve_inputs() as groups,
        calibration_variances() as shifts,
        fitted_models(sample) as models,
    ):
        result = sample.fit(version, seed)
    row["calls"] = len(calls)
    row["calibrated_groups"] = sorted(groups)
    branch, x, v = trace_fit(result, probe, calls, law, version, groups)
    row["branch"] = branch
    row["nuisance"] = diagnostics(sample, result, models, stable)
    if not row["nuisance"]["converged"]:
        row["errors"].append("learner or targeting convergence")
    for group, f in result.repeats[0].fluctuations.items():
        for a, q in f.targeted.arms.items():
            key = f"targeted/{group}/{a}"
            same(q, stable.setdefault(key, q.copy()), key)
    if law > 15:
        if version == "guarded":
            stable["audit"] = reconstruct(x, sample, branch, v)
        # After an earlier failed audit still execute each required forced fit.
        if "audit" not in stable:
            raise ValueError("guarded audit unavailable")
        guard, blocks, candidates = stable["audit"]
        equal_mechanism(v, candidates[branch])
        changes = differences(x, blocks, candidates["20"], v, branch, targets)
        counts = guard["counts"][branch]
    else:
        guard = {"reason": "cross_fit" if version != "M1" else "calibration_off", "eligible": False}
        if version != "M1":
            equal_mechanism(v, stable.setdefault("cross_fit", v))
        changes = {
            c: {"membership_changed": False, "weight_changed": False, "max_abs": 0.0}
            for name in targets
            for c in COMPONENTS[name]
        }
        counts = {}
    row.update(eligible=guard["eligible"], guard=guard)
    row["targets"] = readings(law, targets, result, probe, shifts, changes, counts, version)
    for target, reading in row["targets"].items():
        for key in ("label_mismatch", "safety_mismatch", "two_part_mismatch"):
            if reading[key]:
                row["errors"].append(f"{target}: {key}")


def run_draw(
    law: int, i: int, data_seed: np.random.SeedSequence, fit_seed: int, smoke: bool
) -> dict[str, Any]:
    drawn = sample(law, np.random.default_rng(data_seed))
    stable = {}
    output = {}

    def fit(version):
        start = time.process_time()
        wall = time.perf_counter()
        row = {"errors": []}
        try:
            if version == "uncal":
                base = output["guarded"]
                row.update(
                    branch="20",
                    eligible=False,
                    guard=base["guard"],
                    nuisance=base["nuisance"],
                    calls=0,
                    targets={k: uncal(base["targets"][k]) for k in s.EY1_ATE},
                )
            else:
                _one(drawn, fit_seed, version, stable, row)
        except Exception as exc:
            # Preserve version and stage diagnostics. An error always blocks progression.
            row["errors"].append(f"{type(exc).__name__}: {exc}")
        row["seconds"] = time.process_time() - start
        row["wall_seconds"] = time.perf_counter() - wall
        try:
            output[version] = canonical(row)
        except (ValueError, TypeError, AttributeError, OverflowError) as exc:
            # A nonfinite fit must still trigger a same-sample diagnostic. Never
            # let one unserializable version erase the other versions or errors.
            output[version] = {
                "errors": [
                    *map(str, row["errors"]),
                    f"invalid JSON fit: {type(exc).__name__}: {exc}",
                ],
                "seconds": row["seconds"],
                "wall_seconds": row["wall_seconds"],
            }

    for version in versions(law, i, smoke):
        fit(version)
    if law <= 15 and i >= 20:
        reason = failure(law, i, output)
        if reason is not None:
            fit("20")
            output["20"]["diagnostic_for"] = reason
    return output
