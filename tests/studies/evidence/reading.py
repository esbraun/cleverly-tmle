"""Check raw study observations and recorded losses before any summary."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import replication
from .inference import binary_pairs
from .shards import Output, census, decode, integer, require

AVAILABILITY = {"maximum_withheld", "minimum_shown", "minimum_withheld"}
LEGS = {
    "delivered_floor": {"delivered_floor"},
    "shown_upper": {"shown_upper"},
    "split": {"delivered_floor", "shown_upper"},
    "worst_band": {"delivered_floor", "worst_upper"},
    "worst_upper": {"worst_upper"},
    "report": set(),
    **{x: {x} for x in AVAILABILITY},
}


def check_rules(rules, gates, outputs):
    require(
        type(rules) is tuple
        and all(type(x) is tuple and len(x) == 2 for x in rules)
        and tuple(sorted(rules)) == rules
        and len(dict(rules)) == len(rules),
        "rules",
    )
    policies = dict(rules)
    for name, g in gates.items():
        rule = policies.get(name)
        if rule not in (*LEGS, "shown_only", "forbidden"):
            raise ValueError(f"Missing withheld rule for {name}.")
        require(
            {"population", "indicator", "status", "sentinel", "legs", "members"} <= g.keys()
            and g["sentinel"] in ("missing", "zero"),
            name,
        )
        members = [Output(*x) for x in g["members"]]
        require(members and len(set(members)) == len(members) and set(members) <= outputs, name)
        legs = set(g["legs"])
        if rule == "shown_only":
            a = g.get("availability")
            require(
                legs
                and legs <= {"shown_floor", "shown_upper"}
                and policies.get(a) in AVAILABILITY
                and a in gates
                and gates[a]["population"] == g["population"]
                and sorted(gates[a]["members"]) == sorted(g["members"])
                and gates[a]["status"] == g["status"],
                name,
            )
        elif rule == "forbidden":
            require(legs and legs <= set(binary_pairs(0, 0, 0, 0, 0, 0)), name)
        else:
            require(legs == LEGS[rule], name)
        require(all(x is not None for x in g["legs"].values()), name)
        if legs & {"shown_upper", "shown_floor"}:
            require(integer(g.get("minimum"), 1), name)
    require(policies.keys() == gates.keys(), "rules")


def bit(value):
    if (
        not isinstance(value, (bool, np.bool_, int, float, np.integer, np.floating))
        or isinstance(value, np.timedelta64)
        or value not in (0, 1)
    ):
        raise ValueError("Invalid coverage at observation: flag.")
    return int(value)


def coverage(row, *, truth, sentinel, require_se=True):
    """Validate a closed interval on its original scale. Return status and event."""
    try:
        held = bit(row["withheld"])
        if row["truth"] != truth or not np.isfinite(truth):
            raise ValueError
        lo, hi, hit = row["low"], row["high"], row["covered"]
        if held:
            if not (
                pd.isna(lo)
                and pd.isna(hi)
                and (
                    pd.isna(hit) if sentinel == "missing" else sentinel == "zero" and bit(hit) == 0
                )
            ):
                raise ValueError
            return held, 0
        if not (
            np.isfinite(lo) and np.isfinite(hi) and lo <= hi and bit(hit) == int(lo <= truth <= hi)
        ):
            raise ValueError
        if require_se and not (np.isfinite(row["std_error"]) and row["std_error"] > 0):
            raise ValueError
        return held, bit(hit)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"Invalid coverage at {row.get('replicate')}: interval.") from exc


@dataclass(frozen=True)
class Counts:
    n: int
    w: int
    h: int
    k: int

    def __post_init__(self):
        binary_pairs(self.n, self.w, self.h, self.k, 0, 0)

    @property
    def shown(self):
        return self.n - self.w

    @property
    def rates(self):
        return (self.h / self.n if self.n else None, self.h / self.shown if self.shown else None)

    def completions(self):
        yield binary_pairs(self.n, self.w, self.h, 0, 0, 0)
        for j in range(self.k + 1):
            for v in range(self.k - j + 1):
                yield binary_pairs(self.n, self.w, self.h, self.k, j, v)

    def passes(self, rule, gate, judge):
        """Use the study's original judge, including strictness and confidence."""
        if not self.n:
            raise ValueError("No surviving fit for gate.")
        if rule not in (*LEGS, "shown_only", "forbidden"):
            raise ValueError("Missing withheld rule for gate.")
        if rule == "report":
            return None
        if rule == "forbidden" and self.w + self.k:
            return False
        if rule not in AVAILABILITY and (not self.shown or self.shown < gate.get("minimum", 1)):
            return False
        return all(
            judge(leg, pairs[leg], threshold)
            for pairs in self.completions()
            for leg, threshold in gate["legs"].items()
        )


def count_row(requested, failed, withheld, shown, covered):
    if (
        not all(integer(x) for x in (requested, failed, withheld, shown, covered))
        or failed + withheld + shown != requested
    ):
        raise ValueError("Invalid coverage at observation: counts.")
    return Counts(shown + withheld, withheld, covered, failed)


def group(task):
    return f"{task.label}/{task.cell}/r{task.replicate:09d}"


def check_failure(task, record, implementation, attempt=None):
    r = decode(task.request)
    if not (
        isinstance(record, dict)
        and all(type(v) in (str, int) for v in record.values())
        and record.keys() == set(replication.FAILURE_FIELDS)
        and record["implementation"] == implementation
        and record["group_id"] == group(task)
        and record["class"] in (replication.FITTING_FAILURE, replication.INVALID_RESULT)
        and record["scenarios"] == ";".join(r["scenarios"])
        and type(record["replicates"]) in (str, int)
        and str(record["replicates"]) == str(task.replicate)
        and integer(record["attempt"], 1)
        and (attempt is None or attempt == record["attempt"])
        and str(record["seed"]) == ("NA" if r["seed"] is None else str(r["seed"]))
    ):
        raise ValueError(f"Invalid failure at {group(task)}.")


def records(frame):
    if not frame.columns.is_unique:
        raise ValueError("Invalid row at table: columns.")
    for values in frame.itertuples(index=False, name=None):
        yield dict(zip(frame.columns, values, strict=True))


@dataclass(frozen=True)
class Checked:
    rows: pd.DataFrame
    failures: pd.DataFrame
    counts: dict[str, Counts]


def read(plan, rows, failures, *, identify, validate):
    spec = plan.spec
    tasks = {group(t): t for t in plan.tasks}
    expected = {o: t for t in plan.tasks for o in t.outputs}
    membership = defaultdict(list)
    counts = {}
    for name, g in spec["gates"].items():
        counts[name] = [0, 0, 0, 0]
        for x in g["members"]:
            membership[Output(*x)].append(name)
    lost = set()
    actual = []
    for f in records(failures):
        key = f.get("group_id")
        if key not in tasks or key in lost:
            raise ValueError(f"Invalid failure at {key}.")
        task = tasks[key]
        check_failure(task, f, spec["implementation"], decode(task.request).get("attempt", 1))
        lost.add(key)
        for o in task.outputs:
            actual.append(o)
            for name in membership[o]:
                counts[name][3] += 1
    for row in records(rows):
        o = identify(row)
        if not isinstance(o, Output):
            raise ValueError("Invalid row at table: ID.")
        actual.append(o)
    census("Row", expected.keys(), actual)
    totals = Counter((t.label, t.cell) for t in plan.tasks)
    failed = Counter((tasks[k].label, tasks[k].cell) for k in lost)
    for cell, n in totals.items():
        if failed[cell] == n:
            raise ValueError(f"No surviving fit for {cell}.")
    for row in records(rows):
        o = identify(row)
        t = expected[o]
        cell = t.label, t.cell
        for field, value in (
            ("requested_replicates", totals[cell]),
            ("failed_replicates", failed[cell]),
        ):
            if field in row and (not integer(row[field]) or row[field] != value):
                raise ValueError(f"Invalid row at {o}: {field}.")
        events = list(validate(row))
        census("Row", membership[o], [name for name, _, _ in events])
        for name, w, h in events:
            w, h = bit(w), bit(h)
            if w and h:
                raise ValueError(f"Invalid coverage at {o}: withheld.")
            c = counts[name]
            c[0] += 1
            c[1] += w
            c[2] += h
    if lost and plan.losses == "refuse":
        raise ValueError(f"Recorded fit failures prevent publication: {sorted(lost)}.")
    for name, c in counts.items():
        if not c[0]:
            raise ValueError(f"No surviving fit for {name}.")
    return Checked(rows, failures, {name: Counts(*c) for name, c in counts.items()})


def read_merged(plan, merged, *, identify, validate, direct, expand):
    """Check direct children at their source before deriving the remaining rows."""
    frames = []
    errors = []
    for task, (actual, value, failure) in zip(plan.tasks, merged, strict=True):
        if task != actual or (value is None) == (failure is None):
            raise ValueError(f"Invalid row at {group(task)}: outcome.")
        if failure is not None:
            errors.append(failure)
            continue
        direct_ids = tuple(direct(task))
        require(set(direct_ids) <= set(task.outputs), "direct")
        census("Row", direct_ids, [identify(row) for row in records(value)])
        frame = expand(task, value)
        census("Row", task.outputs, [identify(row) for row in records(frame)])
        frames.append(frame)
    if frames and any(
        not f.columns.equals(frames[0].columns) or not f.dtypes.equals(frames[0].dtypes)
        for f in frames
    ):
        raise ValueError("Invalid row at table: schema.")
    rows = pd.concat(frames) if frames else pd.DataFrame()
    return read(plan, rows, pd.DataFrame(errors), identify=identify, validate=validate)
