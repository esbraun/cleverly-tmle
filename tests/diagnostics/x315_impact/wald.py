"""Count-first H1 and D2 probes. Sample generation belongs to runner preflight only."""

import json
import math
import subprocess
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from cleverly._inference_status import supplies_inference
from tests.studies import asymmetric_wald_properties as asym
from tests.studies import small_sample_wald_properties as small
from tests.studies.evidence import property_failures, replication

from .interface import Key, Pair
from .wald_reader import (
    H1,
    LOST,
    OWNER,
    POOL,
    SWAP,
    endpoints,
    falsifiers,
    outcomes,
    project,
    totals,
    verdict,
)

PIN = "c7f6f61e36b4d2d9c449886d215934e609553409"
READERS = {"small_sample_wald": small, "asymmetric_wald": asym}


def artifact(registration, name):
    return subprocess.check_output(
        ["git", "show", f"{PIN}:tests/canonical/{registration}/{name}"],
        cwd=Path(__file__).resolve().parents[3],
    )


def count(frame):
    if len(frame) != 2000 or not frame["A"].isin([0, 1]).all():
        raise ValueError("expected 2000 binary treatment rows")
    return int(frame["A"].sum())


def eligible(treated):
    return min(treated, 2000 - treated) >= 160


def json_row(row):
    out = {}
    for k, value in row.items():
        if hasattr(value, "item"):
            value = value.item()
        out[k] = str(value) if isinstance(value, float) and not math.isfinite(value) else value
    return out


class Wald:
    def __init__(self, registration):
        self.registration = registration
        self.reader = READERS[registration]
        self.groups = ("d2", H1) if self.reader is asym else (H1,)
        self.offsets = (0, 2000) if self.reader is asym else (0,)
        self.width = 200 if self.reader is asym else 240
        self.size = len(self.offsets) * 2000
        self.ids = range(self.size)
        self.seed = 2026111301 if self.reader is asym else 2026111201
        self.cells = {
            name.split("/")[1]: label
            for label in self.groups
            for name in self.reader._cells_of((label, 0))
            if not name.startswith("reported/")
        }

    def source_size(self, cell):
        source = OWNER if cell == SWAP else cell.split("__", 1)[0]
        return self.reader.study.GROUP_OF_CELL[source].n

    def anchors(self):
        p = self.reader
        raw = artifact(self.registration, "manifest.json")
        manifest = json.loads(raw)
        if (
            manifest["configuration"]["seed"] != self.seed
            or p.STUDY.seed != self.seed
            or tuple(p.STUDY.margins.calibration_coverage) != (0.92, 0.98)
            or p.STUDY.margins.confidence_level != 0.99
            or (
                p is asym
                and (
                    p.study.LEG_REPLICATES != 2000
                    or p.study.TAIL_THRESHOLD != 0.04
                    or p.study.PAIRED_GAIN_LEVEL != 0.995
                )
            )
        ):
            raise ValueError("registered Wald thresholds or seed changed")

        def read(name):
            content = artifact(self.registration, name)
            if sha256(content).hexdigest() != manifest["sha256"][name]:
                raise ValueError(f"unverified historical {name}")
            return BytesIO(content)

        summary = pd.read_csv(read("properties.csv"), float_precision="round_trip").set_index(
            "cell"
        )
        checks = pd.read_csv(read("falsifiers.csv"), float_precision="round_trip")
        rows = pd.read_parquet(read("property-replicates.parquet"))
        self.history = {}
        sources = dict.fromkeys(self.cells)
        if p is asym:
            sources.update({SWAP: OWNER, "d1_ate": None})
        for cell, source in sources.items():
            block = rows.loc[rows.cell == (source or cell)]
            if (
                len(block) != self.size
                or sorted(block.replicate.tolist()) != list(self.ids)
                or not (block.n == self.source_size(cell)).all()
                or summary.loc[cell, "n"] != self.source_size(cell)
                or not (block.requested_replicates == self.size).all()
                or int(summary.loc[cell, "failed_replicates"]) != 0
            ):
                raise ValueError(f"incompatible registered Wald IDs or losses for {cell}")
            self.history[cell] = outcomes(p, block, cell == SWAP)
        self.registered = {}
        readings = {}
        for cell in [*self.cells, *([SWAP, POOL] if p is asym else [])]:
            phases = [Counter(self.vector(cell, range(i, i + 2000), {})) for i in self.offsets]
            self.registered[cell] = phases
            limits = endpoints(p, cell, phases)
            readings[cell] = limits
            if cell == POOL:
                line = checks.loc[checks.cell == POOL].iloc[0]
                if not math.isclose(
                    line.value, limits["gain_lower"]["value"], abs_tol=1e-14, rel_tol=0
                ):
                    raise ValueError("pooled mover gain disagrees")
                continue
            line = summary.loc[cell]
            for key, item in limits.items():
                if not math.isclose(line[key], item["value"], abs_tol=1e-14, rel_tol=0):
                    raise ValueError(f"historical Wald limit mismatch {cell}/{key}")
            full, first = totals(sum(phases, Counter())), totals(phases[0])
            expected = {"shown_replicates": full["shown"], "replicates": self.size}
            if p is asym:
                expected.update(below_count=full["below"], above_count=full["above"])
                if cell != SWAP:
                    expected.update(
                        leg_shown=first["shown"], leg_replicates=2000, leg_survivors=2000
                    )
                if cell == OWNER:
                    expected.update(gain_b=full["wins"], gain_c=full["losses"])
            if any(line[k] != n for k, n in expected.items()) or line.passed != verdict(
                cell, limits
            ):
                raise ValueError(f"historical Wald counts or decision mismatch {cell}")
        original = falsifiers(p, readings)
        fired = {row.falsifier + "/" + row.cell: bool(row.fired) for row in checks.itertuples()}
        if any(fired[k] != value for k, value in original.items()):
            raise ValueError("historical Wald falsifier mismatch")
        self.decisions = {k: verdict(k, v) for k, v in readings.items()}
        self.original = original
        return {
            "manifest_sha256": sha256(raw).hexdigest(),
            "pin": PIN,
            "seed": self.seed,
            "stream": "property_sample",
            "groups": list(self.groups),
            "fit_seed": 0,
            "source_sizes": {cell: self.source_size(cell) for cell in sources},
            "requested": self.size,
            "offsets": list(self.offsets),
            "phase_counts": self.registered,
            "limits": readings,
            "passed": self.decisions,
            "falsifiers": original,
        }

    def preflight(self):
        from cleverly.estimators._propensity_calibration import _POOL_MIN

        if _POOL_MIN != 160:
            raise ValueError("arm minimum changed")
        ordered = self.reader.payloads(groups=self.groups)
        if ordered != [(g, i) for g in self.groups for i in self.ids]:
            raise ValueError("registered sample order changed")
        treated = {g: [] for g in self.groups}
        for g, i in ordered:
            treated[g].append(count(self.reader._draw(g, i)))
        return {"treated": treated, "n": 2000, "minimum": 160, "seed": self.seed}

    def configure(self, preflight):
        self.treated = preflight["treated"]
        if (
            preflight["n"] != 2000
            or preflight["minimum"] != 160
            or preflight["seed"] != self.seed
            or set(self.treated) != set(self.groups)
            or any(
                len(v) != self.size or any(type(x) is not int or not 0 <= x <= 2000 for x in v)
                for v in self.treated.values()
            )
        ):
            raise ValueError("incomplete Wald count census")

    def round_at(self, index):
        return tuple(
            Key(
                g,
                i,
                {
                    "stream": "property_sample",
                    "study_seed": self.seed,
                    "sample_seed": int(
                        self.reader.stream_seed(self.reader.STUDY, "property_sample", g, i)
                    ),
                    "fit_seed": 0,
                    "treated": self.treated[g][i],
                },
            )
            for g in self.groups
            for offset in self.offsets
            if eligible(self.treated[g][i := offset + index])
        )

    def rounds(self):
        for i in range(self.width):
            if group := self.round_at(i):
                yield group

    def evaluate(self, key):
        p = self.reader
        label, i = key.route, key.replicate
        frame = p._draw(label, i)
        if count(frame) != key.payload["treated"]:
            raise ValueError("arm census mismatch")
        support = {}
        fit_group = p.study.fit_group

        def observe(group, frame):
            fits = fit_group(group, frame)
            result = fits if p is asym else fits["main"]
            for target in ("ey[0]", "ey[1]", "ate"):
                estimate = result[target]
                support[target] = {
                    "status": str(estimate.inference),
                    "inference_available": bool(supplies_inference(estimate.inference)),
                    "label": str(estimate.support.label),
                    "point": float(estimate.psi),
                }
            return fits

        # Classify a single attempt as in ordinary._fit. The batch driver's
        # all-lost veto belongs to the reconstructed stream, never a singleton.
        payload = (label, i)
        cell = p._cell_of(payload)
        implementation = p.STUDY.implementation
        plan = replication._Plan(
            replication._PropertyFit(p.splat_drawn(p._replicate), None, p._cells_of, frozenset()),
            lambda _: frame,
            None,
            replication._PropertyRowCheck(None, None),
            "properties",
            implementation,
            None,
            replication._Scenarios(p._cells_of, {}),
        )
        task = replication._Task(
            payload,
            0,
            i,
            cell,
            key.payload["sample_seed"],
            replication._ident(implementation, "properties", cell, i),
        )
        with patch.object(p.study, "fit_group", observe):
            rows, failure = replication._fit(plan, task)
        if failure is not None:
            return {"failure": json_row(failure), "support": support}
        if len(support) != 3:
            raise ValueError("unaccounted Wald fit")
        states = {}
        for row in rows:
            cell = row["cell"]
            if cell in self.cells:
                block = pd.DataFrame([row])
                states[cell] = outcomes(p, block)[i]
                if p is asym and cell == OWNER:
                    states[SWAP] = outcomes(p, block, True)[i]
        return {"rows": [json_row(r) for r in rows], "support": support, "states": states}

    def check(self, pair: Pair):
        a, b = pair.before, pair.head
        if a.get("failure") != b.get("failure"):
            raise ValueError("changed Wald fit failure")
        for key, old in a["support"].items():
            new = b["support"][key]
            if (
                old["point"] != new["point"]
                or (new["label"] == "supported" and old["label"] != "supported")
                or (new["inference_available"] and not old["inference_available"])
            ):
                raise ValueError("changed Wald point or support promotion")
        for key, state in a.get("states", {}).items():
            if state.startswith("withheld") and not b["states"][key].startswith("withheld"):
                raise ValueError("Wald interval promotion")

    def vector(self, cell, indices, overrides):
        cells = ["d1_ate", "d2_ate"] if cell == POOL else [cell]
        return [overrides.get((c, i), self.history[c][i]) for c in cells for i in indices]

    def loss_counts(self, pairs, completed):
        # The census restores every forced-zero success. Prefix checks use
        # original group order, not the interleaved order of measured fits.
        counts = {}
        attempted = completed * len(self.offsets)
        bound = property_failures.allowed(self.reader.FAILURE_BOUND, attempted)
        for group in self.groups:
            lost = {
                p.key.replicate for p in pairs if p.key.route == group and "failure" in p.before
            }
            if set(range(replication.SYSTEMATIC_PREFIX)) <= lost:
                raise replication.SystematicFailure(f"systematic Wald failure in {group}")
            if len(lost) > bound:
                raise ValueError(f"{group} Wald failures exceed {bound} of {attempted}")
            counts[group] = {"lost": len(lost), "allowed": bound, "attempted": attempted}
        return counts

    def summarize(self, pairs):
        eligible_counts = {g: sum(map(eligible, v)) for g, v in self.treated.items()}
        report = {
            "count_eligible": eligible_counts,
            "forced_zero": {g: self.size - v for g, v in eligible_counts.items()},
            "exact": not any(eligible_counts.values()),
        }
        if report["exact"]:
            if pairs:
                raise ValueError("unexpected Wald fit")
            return {**report, "passed": self.decisions, "falsifiers": self.original}
        expected = []
        completed = 0
        for i in range(self.width):
            group = self.round_at(i)
            if len(expected) + len(group) > len(pairs):
                break
            expected.extend(group)
            completed += 1
        if expected != [pair.key for pair in pairs] or completed == 0:
            raise ValueError("incomplete Wald pair or round")
        sides = [{}, {}]
        support = Counter()
        for pair in pairs:
            self.check(pair)
            for key, old in pair.before["support"].items():
                support[
                    key
                    + "/"
                    + old["label"]
                    + "/"
                    + old["status"]
                    + " to "
                    + pair.head["support"][key]["label"]
                    + "/"
                    + pair.head["support"][key]["status"]
                ] += 1
            for side, values in zip(sides, (pair.before, pair.head), strict=True):
                for cell, g in self.cells.items():
                    if g != pair.key.route:
                        continue
                    for name in [cell, SWAP] if self.reader is asym and cell == OWNER else [cell]:
                        side[name, pair.key.replicate] = (
                            LOST if "failure" in values else values["states"][name]
                        )
        report["losses"] = self.loss_counts(pairs, completed)
        results = {}
        for cell, registered in self.registered.items():
            vectors = [
                [self.vector(cell, range(i, i + completed), side) for i in self.offsets]
                for side in sides
            ]
            results[cell] = project(self.reader, cell, registered, *vectors)
        translated = {k: v["translated"] for k, v in results.items()}
        unresolved = any(
            clause["passed"] is None
            for k, limits in translated.items()
            if k not in (POOL, SWAP)
            for name, clause in limits.items()
            if name != "gain_lower"
        )
        conflicts = [k for k, v in results.items() if v["review"]]
        failures = [k for k, v in results.items() if self.decisions[k] and v["passed"] is False]
        return {
            **report,
            "attempts_per_phase": completed,
            "fitted_pairs": len(pairs),
            "support_transitions": dict(support),
            "cells": results,
            "projected_failures": failures,
            "review": conflicts,
            "falsifiers": None if unresolved else falsifiers(self.reader, translated),
            "inconclusive": not failures or bool(conflicts),
            "shortfall_per_phase": self.width - completed,
        }


def build(registration: str):
    return Wald(registration)
