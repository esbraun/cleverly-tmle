"""Exact coverage, failure fills and the reporting-only normal comparison."""

import hashlib
import json
import math

import pandas as pd

from tests.studies.evidence import failures
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts as pv

from .bands import K1, TRIAL, check_prefix, transitions
from .primary import _table
from .property_reader import _conjoin, _exact, _switches

COVERAGE = ("coverage", "coverage_ci_lower", "coverage_ci_upper")
GAIN = ("coverage_gain_ci_lower", "coverage_gain_ci_upper")


def _clauses(role, values):
    if role == "positive":
        ends = [("coverage_ci_lower", ">=", 0.92), ("coverage_ci_upper", "<=", 0.98)]
    elif role in ("control", K1):
        ends = [("coverage_ci_upper", "<", 0.90 if role == K1 else 0.95)]
    elif role in ("reference_control", "diagnostic"):
        return {}
    else:
        raise ValueError(f"unknown role: {role}")
    out = {}
    for name, op, bound in ends:
        x = values[name]
        slack = x - bound if op == ">=" else bound - x
        out[name] = {
            "value": x,
            "op": op,
            "boundary": bound,
            "slack": slack,
            "passed": bool(slack > 0 if op == "<" else slack >= 0),
        }
    return out


def _k1(probe, frame):
    return probe.module.coverage_row(frame, probe.study, K1, "control", target="control")


def _values(row):
    names = (*COVERAGE, *GAIN) if row["role"] == "reference_control" else COVERAGE
    return {k: float(row[k]) for k in names}


def _trial_anchor(probe, manifest):
    study = probe.study
    row = (
        _table(study, manifest, "controls.csv")
        .query("control == @K1")
        .set_index("control", verify_integrity=True)
        .loc[K1]
    )
    total = study.replicates
    hits = round(row.value * total)
    # coverage_row depends only on these indicator counts. No sample or fit.
    recovered = _k1(
        probe,
        pd.DataFrame(
            {
                "scenario": TRIAL,
                "control_truth": 0,
                "control_ci_lower": [0] * hits + [1] * (total - hits),
                "control_ci_upper": 1,
            }
        ),
    )
    if any(row[k] != v for k, v in recovered.items() if k != "control"):
        raise ValueError("K1 reader mismatch")
    return {
        K1: {
            "role": K1,
            "replicates": total,
            "coverage": row.value,
            "coverage_ci_lower": row.lower,
            "coverage_ci_upper": row.upper,
            "passed": bool(row.passed),
        }
    }


def anchors(probe):
    study = probe.study
    data = study.artifact("manifest.json").read_bytes()
    manifest = json.loads(data)
    config = manifest["configuration"]
    bound = study.failure_bound[study.implementation] if probe.trial else probe.module.FAILURE_BOUND
    if (
        manifest["slug"] != study.slug
        or config["seed"] != study.seed
        or config["replicates"] != study.replicates
        or config["n"] != study.n
        or config["margins"] != study.margins.as_json()
        or config.get("resampling_seed") != study.resampling_seed
        or config["failure_bound"] != study.failure_bound
        or (not probe.trial and config["property_failure_bound"] != bound)
        or bound != 0.01
        or failures.FAILURES in manifest["sha256"]
    ):
        raise ValueError("changed declaration or losses")
    if probe.trial:
        cells = _trial_anchor(probe, manifest)
    else:
        source = _table(study, manifest, "properties.csv").set_index("cell", verify_integrity=True)
        cells = {}
        for stream in probe.streams.values():
            key = stream[0]
            for name in key.payload["cells"]:
                row = source.loc[name]
                if (
                    row["property"] != probe.module.FAMILY
                    or row.n != key.payload["n"]
                    or row.replicates != key.payload["requested"]
                    or row.failed_replicates
                ):
                    raise ValueError("band anchor mismatch")
                cells[name] = dict(
                    role=row.role,
                    replicates=int(row.replicates),
                    **_values(row),
                    passed=bool(row.passed),
                    property_passed=bool(row.property_passed),
                )
        frame = source.loc[list(cells)].reset_index()
        ctx = pf.module_context(study, pd.DataFrame(), frame, {}, probe.module)
        read = pf.rule_verdicts(pv.simultaneous_rule(), frame, ctx)
        for row in read.itertuples():
            if (
                row.passed != cells[row.cell]["passed"]
                or row.property_passed != cells[row.cell]["property_passed"]
            ):
                raise ValueError("registered band reader mismatch")
    for cell in cells.values():
        n = cell["replicates"]
        hits = round(cell["coverage"] * n)
        ci = _exact(hits, n, 0.99)["interval"]
        if not all(
            math.isclose(x, y, abs_tol=1e-13, rel_tol=1e-12)
            for x, y in zip(
                (hits / n, ci["low"], ci["high"]), (cell[k] for k in COVERAGE), strict=True
            )
        ):
            raise ValueError("registered coverage mismatch")
        cell["clauses"] = _clauses(cell["role"], cell)
        cell["allowed_losses"] = pf.allowed(bound, n)
        if all(c["passed"] for c in cell["clauses"].values()) != cell["passed"]:
            raise ValueError("registered decision mismatch")
    return {
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
        "sha256": manifest["sha256"],
        "configuration": config,
        "cells": cells,
        "bound": bound,
    }


def _side(probe, draws):
    losses = [d["failure"] for d in draws if d["failure"]]
    frame = pd.DataFrame([row for d in draws for row in d["rows"]])
    n = len(draws)
    result = {"requested": n, "lost": len(losses), "kept": n - len(losses), "rows": {}}
    if frame.empty or (not probe.trial and n - len(losses) < 2):
        return result
    if probe.trial:
        row = _k1(probe, frame)
        result["rows"][K1] = {
            "coverage": row["value"],
            "coverage_ci_lower": row["lower"],
            "coverage_ci_upper": row["upper"],
            "passed": row["passed"],
        }
        return result
    records = pd.DataFrame(losses) if losses else None
    stamped = pf.stamp(frame.assign(requested_replicates=n), records)
    summary = probe.module.summarize_properties(stamped)
    witnesses = None
    if losses:
        witnesses = pd.DataFrame(
            [
                {
                    "property": probe.module.FAMILY,
                    "cell": name,
                    "replicate": i,
                    "statistic": probe.module.PROPERTY_WITNESS.name,
                    "value": draw["witness"],
                }
                for i, draw in enumerate(draws)
                for name in frame.cell.unique()
            ]
        )
    accounting = pf.property_accounting(
        stamped, records, summary, record=probe.study, module=probe.module, witnesses=witnesses
    )
    result["accounting"] = accounting.to_dict("records")
    corrected = pf.correct_properties(summary, accounting, module=probe.module)
    for row in corrected.to_dict("records"):
        result["rows"][row["cell"]] = dict(
            **_values(row), passed=row["passed"], property_passed=row["property_passed"]
        )
    return result


def _indicators(draws, name):
    rows = []
    for draw in draws:
        if draw["failure"]:
            rows.append({"failure": True, "covered": 0, "rejected": 0})
        else:
            (item,) = [row for row in draw["rows"] if row["cell"] == name]
            rows.append(
                {"failure": False, "covered": item["covered"], "rejected": 1 - item["covered"]}
            )
    return pd.DataFrame(rows)


def _filled(row, flags, trial):
    values = {k: row[k] for k in COVERAGE}
    if not trial and flags.failure.any():
        # S2 tests every integer split. CP monotonicity puts the worst lower
        # and upper ends at the two extremes, in addition to complete cases.
        hits = flags.covered.sum()
        low = _exact(hits, len(flags), 0.99)["interval"]["low"]
        high = _exact(hits + flags.failure.sum(), len(flags), 0.99)["interval"]["high"]
        values.update(
            coverage_ci_lower=min(low, values["coverage_ci_lower"]),
            coverage_ci_upper=max(high, values["coverage_ci_upper"]),
        )
    return values


def _project(anchor, left, right):
    return {k: anchor[k] + (right[k] - left[k]) for k in left}


def _cell(probe, name, left, right, a, b):
    anchor = probe.reference["cells"][name]
    role = anchor["role"]
    old = pd.Series(
        {
            "replicates": anchor["replicates"],
            "coverage": anchor["coverage"],
            "rejection_rate": 1 - anchor["coverage"],
        }
    )
    switches = _switches(left, right, old, probe.reference["bound"], 0.99)
    out = {"switches": switches, "passed": None}
    if name not in a["rows"] or name not in b["rows"]:
        return out
    x, y = a["rows"][name], b["rows"][name]
    values = _project(anchor, _values(dict(x, role=role)), _values(dict(y, role=role)))
    filled = _project(anchor, _filled(x, left, probe.trial), _filled(y, right, probe.trial))
    out.update(
        translated=values,
        clauses=_clauses(role, values),
        filled=filled,
        filled_clauses=_clauses(role, filled),
    )
    if role == "reference_control":
        out["gain_aligned"] = left.failure.equals(right.failure)
        if not out["gain_aligned"]:
            for k in GAIN:
                values[k] = None
    if out["clauses"]:
        cases = switches["covered"]["adjacent"]
        for case in cases:
            shown = case["shown"]["interval"]
            if not shown:
                case["passed"] = None
                continue
            lo, hi = shown["low"], shown["high"]
            if not probe.trial:
                lo = min(lo, case["filled_low"]["interval"]["low"])
                hi = max(hi, case["filled_high"]["interval"]["high"])
            case["clauses"] = _clauses(role, {"coverage_ci_lower": lo, "coverage_ci_upper": hi})
            case["passed"] = case["within_bound"] and all(
                c["passed"] for c in case["clauses"].values()
            )
        limits = {case["passed"] for case in switches["loss"]["adjacent"]}
        out["passed"] = _conjoin(
            [
                next(iter(limits)) if len(limits) == 1 else None,
                *(
                    c["passed"]
                    for field in ("clauses", "filled_clauses")
                    for c in out[field].values()
                ),
            ]
        )
        out["sensitivity_conflict"] = {case["passed"] for case in cases} != {out["passed"]}
    return out


def summarize(probe, pairs):
    streams = {}
    if len(pairs) % len(probe.streams) or [p.key for p in pairs] != [
        k for group in list(probe.rounds())[: len(pairs) // len(probe.streams)] for k in group
    ]:
        raise ValueError("incomplete paired rounds")
    prefix = {}
    for pair in pairs:
        check_prefix(prefix, pair)
    for route, stream in probe.streams.items():
        group = [p for p in pairs if p.key.route == route]
        if not group or [p.key for p in group] != stream[: len(group)]:
            raise ValueError("out-of-order or missing stream")
        left, right = [p.before for p in group], [p.head for p in group]
        a, b = _side(probe, left), _side(probe, right)
        names = [K1] if probe.trial else stream[0].payload["cells"]
        cells = {
            name: _cell(probe, name, _indicators(left, name), _indicators(right, name), a, b)
            for name in names
        }
        streams[route] = {
            "before": a,
            "head": b,
            "cells": cells,
            "support": transitions(group),
            "joint_counts": None
            if probe.trial
            else _joint(probe.tables[route], cells, left, right),
            "joint_passed": _conjoin(
                [
                    cell["passed"]
                    for name, cell in cells.items()
                    if probe.reference["cells"][name]["clauses"]
                ]
            ),
        }
    return {
        "streams": streams,
        "review": [
            name
            for name, s in streams.items()
            if s["joint_passed"] is None
            or any(c.get("sensitivity_conflict") for c in s["cells"].values())
            or (s["joint_counts"] is not None and not s["joint_counts"]["adjacent"])
        ],
        "joint_passed": _conjoin([s["joint_passed"] for s in streams.values()]),
        "uncertainty": "Exact directional switches. Nonlinear interval shifts unresolved.",
    }


def registered(probe):
    """Recover the hit patterns of all gated rows and the paired normal arm."""
    from collections import Counter

    rows = _table(probe.study, probe.reference, "property-replicates.parquet")
    out = {}
    for route, stream in probe.streams.items():
        payload = stream[0].payload
        cells = probe.reference["cells"]
        names = [k for k in payload["cells"] if cells[k]["role"] != "diagnostic"]
        frame = rows.loc[rows.cell.isin(payload["cells"])]
        coverage = frame.pivot(index="replicate", columns="cell", values="covered")
        if (
            list(coverage.index) != list(range(payload["requested"]))
            or set(coverage.columns) != set(payload["cells"])
            or not coverage.isin([0, 1]).all().all()
        ):
            raise ValueError("incomplete registered hit table")
        summary = probe.module.summarize_properties(frame)
        for row in summary.to_dict("records"):
            anchor = cells[row["cell"]]
            if (
                row["passed"] != anchor["passed"]
                or row["property_passed"] != anchor["property_passed"]
                or any(
                    not math.isclose(x, anchor[k], abs_tol=1e-13, rel_tol=1e-12)
                    for k, x in _values(row).items()
                )
            ):
                raise ValueError("replicate reader mismatch")
        counts = Counter("".join(str(int(x)) for x in row) for row in coverage[names].to_numpy())
        out[route] = {"names": names, "counts": dict(counts)}
    return out


def _joint(table, cells, left, right):
    from collections import Counter

    from .wald_reader import adjacent

    names = table["names"]

    def code(draw):
        if draw["failure"]:
            return "x" * len(names)
        rows = {r["cell"]: r["covered"] for r in draw["rows"]}
        return "".join(str(int(rows[k])) for k in names)

    old, new = [list(map(code, side)) for side in (left, right)]
    cases = []
    for counts in adjacent(Counter(table["counts"]), Counter(old), Counter(new)):
        lost = counts["x" * len(names)]
        verdicts = {}
        for i, name in enumerate(names):
            hit = sum(n for pattern, n in counts.items() if pattern[i] == "1")
            options = cells[name]["switches"]["covered"]["adjacent"]
            matched = [x for x in options if x["lost"] == lost and x["shown"]["hits"] == hit]
            if not matched:
                break
            if "passed" in matched[0]:
                verdicts[name] = matched[0]["passed"]
        else:
            cases.append(
                {
                    "counts": dict(counts),
                    "lost": lost,
                    "passed": _conjoin(list(verdicts.values())) if verdicts else None,
                }
            )
    result = {
        "names": names,
        "before": dict(Counter(old)),
        "head": dict(Counter(new)),
        "adjacent": cases,
    }
    if len(names) == 3:
        # t, normal and pointwise. The gain is reporting only.
        def gain(code):
            return None if "x" in code else int(code[0]) - int(code[1])

        result["normal_gain_switches"] = {
            f"{i}->{j}": _exact(
                sum(gain(a) == i and gain(b) == j for a, b in zip(old, new, strict=True)),
                len(old),
                0.99,
            )
            for i in (None, -1, 0, 1)
            for j in (None, -1, 0, 1)
        }
    return result
