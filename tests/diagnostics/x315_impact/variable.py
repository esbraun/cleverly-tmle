"""X315 paired in-sample exposure rankings, preserving the complete max-T family."""

import hashlib
from unittest.mock import patch

import pandas as pd

from tests.studies import variable_importance as vi
from tests.studies import variable_importance_properties as vp
from tests.studies.evidence import replication as rep
from tests.studies.evidence.schema import reported_inference

from .interface import Key
from .ordinary import _fingerprint
from .primary import Primary
from .primary_summary import _switch
from .property_reader import PropertyReader

CONFIG = "in_sample"
FOLDED = "cross_fitted"
LIMIT = 200
SCENARIOS = tuple(vi.scenario_name(law, CONFIG) for law in vi.GATED_LAWS)


def _moving(law, configuration=CONFIG):
    cells = [
        (family, cell)
        for family, cell, role in vi.law_cells(law, configuration)
        if role != vi.DIAGNOSTIC
    ]
    return cells + [
        tuple(control.split("/"))
        for key in cells
        for control in vp.DERIVED_CELLS.get("/".join(key), ())
    ]


def build(registration):
    if (
        registration != "variable_importance"
        or vi.STUDY.artifacts.name != registration
        or vi.CONFIGURATIONS != (CONFIG, FOLDED)
        or vi.SEED != 2026112601
        or vi.N != 4000
        or vi.PRIMARY_REPLICATES != 1600
        or vi.DECLARED_REPLICATES != 12000
    ):
        raise ValueError("wrong exposure ranking registration")
    return Variable()


def _property_key(law, i):
    # The original payloads() uses its budget as requested R. Preserve full R
    # here for indexed noise and use attempted R only in the property reader.
    return Key(
        f"property/{law}",
        i,
        {
            "law": law,
            "stream": vp.STREAM,
            "root": vi.SEED,
            "sample_seed": vp.seed(law, i),
            "requested": vp.requested(law),
            "configuration": CONFIG,
            "witness": law == vi.WITNESS_LAW and i < vi.WITNESS_REPLICATES,
            "fit_seed": 0,
            "n": vi.N,
        },
    )


def _payload(key, configurations=(CONFIG,)):
    p = key.payload
    return (
        (p["law"], key.replicate, p["requested"], p["sample_seed"], p["witness"], configurations),
    )


def _property_fit(key, frame):
    controls = frozenset(name for group in vp.DERIVED_CELLS.values() for name in group)
    plan = rep._Plan(
        rep._PropertyFit(vp.fit_replication, 0, vp._cells_of, controls),
        lambda _: frame,
        None,
        rep._PropertyRowCheck(0, None),
        "properties",
        vi.STUDY.implementation,
        None,
        rep._Scenarios(vp._cells_of, vp.DERIVED_CELLS),
    )
    original = _payload(key)
    task = rep._Task(
        original, 0, key.replicate, vp._cell_of(original), key.payload["sample_seed"], ""
    )
    value, failure = rep._fit(plan, task)
    if failure is not None:
        return {
            "failure": failure,
            # The registered key shares losses across both configurations,
            # including diagnostic witnesses and derived calibration controls.
            "registered_failure_unit": vp._cells_of(_payload(key, vi.CONFIGURATIONS)),
            "rows": [
                {"property": family, "cell": cell, "replicate": key.replicate, "failure": True}
                for family, cell in _moving(key.payload["law"])
            ],
        }
    rows, records = value
    rows = vp.with_controls(pd.DataFrame(rows))
    if sorted(rows.property + "/" + rows.cell) != sorted(vp._cells_of(original)):
        raise ValueError("incomplete exposure ranking controls")
    return {"rows": rows.to_dict("records"), "records": records}


def _primary_fit(key, frame, truth):
    scenario = key.payload["scenario"]
    plan = rep._Plan(
        vi._replicate,
        lambda _: (frame, truth),
        None,
        rep._RowCheck(None),
        "primary",
        vi.STUDY.implementation,
        None,
    )
    original = (scenario, key.replicate, vi.N)
    task = rep._Task(original, 0, key.replicate, scenario, key.payload["sample_seed"], "")
    rows, failure = rep._fit(plan, task)
    if failure is not None:
        return {"failure": failure}
    if [row["estimand"] for row in rows] != list(vi.ESTIMANDS):
        raise ValueError("incorrect primary family")
    return {"rows": rows}


def _observe(results):
    support = {}
    for adjust, result in results.items():
        if result.multiplier_seed != 0 or result.multiplier_draws != 10000:
            raise ValueError("changed max-T draws")
        prefix = "" if adjust else "witness/"
        support[prefix + "family"] = {
            "point": None,
            "shown": all(entry.estimate.supplies_inference for entry in result),
            "label": result.adjustment_support.label,
        }
        for entry in vi.fit_order(result):
            e = entry.estimate
            support[prefix + vi.row_name(entry)] = {
                "point": float(e.psi),
                "label": e.support.label,
                "shown": bool(e.supplies_inference),
                "inference": e.inference,
                "interval": list(reported_inference(e)),
                "adjusted_pvalue": entry.adjusted_pvalue,
            }
    return support


class Variable:
    def __init__(self):
        self.primary = Primary(vi.STUDY, SCENARIOS)
        self.reader = PropertyReader(vp, [k for law in vi.GATED_LAWS for k in _moving(law)])

    def anchors(self):
        primary = self.primary.anchors()
        properties = self.reader.anchors()
        raw = vi.STUDY.artifact("properties.csv").read_bytes()
        if hashlib.sha256(raw).hexdigest() != primary["sha256"]["properties.csv"]:
            raise ValueError("property digest changed")
        active = {
            (row.property, row.cell)
            for row in self.reader.frame.itertuples()
            if CONFIG in row.cell and row.role != vi.DIAGNOSTIC
        }
        folded = {key for law in vi.GATED_LAWS for key in _moving(law, FOLDED)}
        if folded != {
            (r.property, r.cell)
            for r in self.reader.frame.itertuples()
            if FOLDED in r.cell and r.role != vi.DIAGNOSTIC
        }:
            raise ValueError("changed folded failure unit")
        if active != self.reader.cells or any(
            properties["cells"]["/".join(k)]["requested"] != vi.DECLARED_REPLICATES
            for k in active | folded
        ):
            raise ValueError("changed joint family membership or registered size")
        return {
            "primary": primary,
            "properties": properties,
            "by_stream": {law: ["/".join(key) for key in _moving(law)] for law in vi.GATED_LAWS},
            "folded_by_stream": {
                law: ["/".join(key) for key in _moving(law, FOLDED)] for law in vi.GATED_LAWS
            },
            "multiplier_seed": 0,
            "multiplier_draws": 10000,
        }

    def rounds(self):
        for i in range(LIMIT):
            yield (
                *(self.primary.key(s, i) for s in SCENARIOS),
                *(_property_key(law, i) for law in vi.GATED_LAWS),
            )

    def evaluate(self, key):
        primary = key.route.startswith("primary/")
        i = key.replicate
        if primary:
            scenario = key.payload["scenario"]
            law, _ = vi.split_scenario(scenario)
            expected = self.primary.key(scenario, i)
        else:
            law = key.payload["law"]
            expected = _property_key(law, i)
        if (
            key != expected
            or law not in vi.GATED_LAWS
            or not 0 <= i < LIMIT
            or (primary and scenario not in SCENARIOS)
        ):
            raise ValueError("unknown ranking key")
        frame, truth = (
            vi._draw((scenario, i, vi.N)) if primary else (vp._draw(_payload(key)), vi.truths(law))
        )
        sample = _fingerprint(frame)
        fit = vi.fit
        results = {}

        def capture(data, configuration, *, adjust=True):
            if configuration != CONFIG or adjust in results:
                raise AssertionError("unexpected ranking fit")
            results[adjust] = fit(data, configuration, adjust=adjust)
            return results[adjust]

        with patch.object(vi, "fit", capture):
            draw = _primary_fit(key, frame, truth) if primary else _property_fit(key, frame)
        if "failure" not in draw:
            if list(results) != ([True, False] if key.payload.get("witness") else [True]):
                raise ValueError("missing exposure ranking")
            if primary:
                result = results[True]
                entries = vi.fit_order(result)
                readings = {
                    "max_t": [entry.adjusted_pvalue for entry in entries],
                    "bh": vi.rank_bh([entry.estimate.pvalue for entry in entries]),
                }
                draw["records"] = [vp.replicate_record(law, CONFIG, True, i, result, readings)]
        return draw | {"truth": truth, "sample": sample, "support": _observe(results)}

    def check(self, pair):
        if pair.key.route.startswith("primary/"):
            self.primary.check(pair)
            return
        a, b = pair.before, pair.head
        if a["sample"] != b["sample"] or a["truth"] != b["truth"]:
            raise ValueError("unpaired exposure ranking")
        for name, new in b["support"].items():
            old = a["support"].get(name, {})
            if (new["label"] == "supported" and old.get("label") != "supported") or (
                new["shown"] and not old.get("shown")
            ):
                raise ValueError("ranking support promotion")
            if old and old["point"] != new["point"]:
                raise ValueError("ranking point changed")
        if "failure" not in a and "failure" not in b and a["support"].keys() != b["support"].keys():
            raise ValueError("ranking family changed")

    def summarize(self, pairs):
        width = 2 * len(SCENARIOS)
        if not pairs or len(pairs) % width or len(pairs) > width * LIMIT:
            raise ValueError("incomplete ranking round")
        frames = ([], [])
        transitions = {}
        lost = {}
        for j, key in enumerate(next(self.rounds())):
            stream = pairs[j::width]
            for i, pair in enumerate(stream):
                expected = (
                    self.primary.key(key.payload["scenario"], i)
                    if j < len(SCENARIOS)
                    else _property_key(key.payload["law"], i)
                )
                if pair.key != expected:
                    raise ValueError("misordered ranking pair")
                self.check(pair)
            transitions[key.route] = _transitions(stream)
            if j < len(SCENARIOS):
                continue
            lost[key.payload["law"]] = {
                side: [p.key.replicate for p in stream if "failure" in getattr(p, side)]
                for side in ("before", "head")
            }
            for side, rows in zip(("before", "head"), frames, strict=True):
                prefix = rep.SYSTEMATIC_PREFIX
                if len(stream) >= prefix and all(
                    "failure" in getattr(p, side) for p in stream[:prefix]
                ):
                    raise rep.SystematicFailure(f"{side} systematic losses in {key.route}")
                for p in stream:
                    rows.extend(
                        row for row in getattr(p, side)["rows"] if row.get("role") != vi.DIAGNOSTIC
                    )
        primary = tuple(p for p in pairs if p.key.route.startswith("primary/"))
        properties = self.reader.summarize(*(pd.DataFrame(rows) for rows in frames))
        folded = _folded_losses(lost, properties)
        return {
            "primary": self.primary.summarize(primary),
            "properties": properties,
            "folded": folded,
            "review_required": [law for law, entry in folded.items() if not entry["carry"]],
            "support": transitions,
        }


def _folded_losses(lost, properties):
    """Carry fixed fits only on unchanged loss sets, never on equal counts alone.

    The full registered key includes both fits. Each gated member has the
    same requested R, zero historical losses and the same bound (anchors).
    The in-sample loss projection therefore applies to its folded partners.
    Changed membership requires review of the folded endpoints even when
    the projected number lost remains within the allowance.
    """
    result = {}
    for law, ids in lost.items():
        source = "/".join(_moving(law)[0])
        cells = ["/".join(k) for k in _moving(law, FOLDED)]
        carry = ids["before"] == ids["head"]
        bound = properties["cells"][source]["loss_bound_passed"]
        result[law] = {
            "lost_ids": ids,
            "carry": carry,
            "cells": cells,
            "loss": properties["switches"][source]["loss"],
            "loss_bound_passed": bound,
            "review": None
            if carry
            else "Changed joint failure unit. Review folded survivor and endpoint changes before retaining this registration.",
        }
        if not carry:
            field = "projected_failures" if bound is False else "unresolved"
            properties[field].extend(
                f"{name}/{leg}" for name in cells for leg in ("passed", "property_passed")
            )
            properties["status"] = (
                "projected failure" if properties["projected_failures"] else "inconclusive"
            )
    return result


def _transitions(stream):
    names = [*vi.ESTIMANDS, "family"]
    if stream[0].key.payload.get("witness"):
        names += ["witness/" + name for name in names]
    result = {}
    for name in names:
        flags = {}
        for state in ("supported", "experimental", "shown", "withheld", "absent"):
            sides = []
            for side in ("before", "head"):
                entries = [getattr(p, side)["support"].get(name) for p in stream]
                sides.append(
                    [
                        state == "absent"
                        if e is None
                        else state in (e["label"], "shown" if e["shown"] else "withheld")
                        for e in entries
                    ]
                )
            flags[state] = _switch(*sides, vi.STUDY.margins.confidence_level)
        result[name] = flags
    return result
