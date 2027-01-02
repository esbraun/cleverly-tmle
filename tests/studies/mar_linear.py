"""Coverage of signed binary risk contrasts. See mar_linear.md for the declaration."""

import argparse
import warnings
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.estimators import TMLE
from cleverly.inference import _hidden as hidden
from cleverly.learners.library import logistic_regression
from tests.canonical import regenerate
from tests.studies import mar_hidden
from tests.studies.evidence import reading, replication, shards
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.shards import require

ROOT = 1844529787
SMOKE = 1844529803
LABEL = "mar_linear"
MACHINE = "c3d-standard-8"
N = 4000
CUTOFF = 3724
# Each positive role owns two fits on one frame. The control has its own stream.
ROLES = ((0, 1), (2, 1), (6, 1), (6, 2), (7, 1))
WEIGHTS = {
    "mean": (0.5, 0.5),
    "near": (1.0, -0.99),
    "dominant": (1.0, 0.1),
    "three": (1.0, -0.5, -0.5),
}


def task(j, i, smoke):
    law, role = ROLES[j]
    root = SMOKE if smoke else ROOT
    arms = ("mean",) if role == 2 else tuple(WEIGHTS)
    req = {
        "coordinates": [root, law + 1, i, role],
        "phase": "confirmation",
        "stream": LABEL,
        "recipe": "default_rng",
        "seed": root,
        "options": {"law": law, "role": role},
        "attempt": 1,
        "scenarios": arms,
    }
    index = j + 1 if smoke else 1 + 40 * j + i // 100
    return shards.Task(
        LABEL,
        str(j),
        i,
        shards.canonical(req),
        tuple(shards.Output(LABEL, str(j), i, k) for k in arms),
        index,
    )


def name(cell, arm):
    return f"{cell}/{arm}"


def plan(smoke):
    tasks = tuple(task(j, i, smoke) for j in range(len(ROLES)) for i in range(2 if smoke else N))
    members = defaultdict(list)
    for t in tasks:
        for o in t.outputs:
            members[name(o.cell, o.arm)].append([LABEL, o.cell, o.replicate, o.arm])
    gates = {}
    rules = {}
    for k, ids in members.items():
        rule = "report"
        if not smoke:
            rule = "delivered_floor"
        rules[k] = rule
        gates[k] = {
            "population": "requested",
            "indicator": "covered",
            "status": "withheld",
            "sentinel": "zero",
            "members": ids,
            "control": k == "3/mean",
            "legs": {} if rule == "report" else {rule: CUTOFF},
        }
    sources = {
        p: shards.sha(regenerate.ROOT / p)
        for p in (
            "tests/studies/mar_linear.py",
            "tests/studies/mar_linear.md",
            "tests/studies/mar_hidden.py",
            "tests/studies/evidence/shards.py",
            "tests/studies/evidence/reading.py",
            "src/cleverly/inference/_hidden.py",
            "src/cleverly/inference/results.py",
            "src/cleverly/inference/influence.py",
            "uv.lock",
        )
    }
    spec = {
        "study": LABEL,
        "implementation": LABEL,
        "mode": "smoke" if smoke else "declared",
        "cap": 2 if smoke else None,
        "versions": regenerate.python_versions(),
        "inputs": {},
        "sources": sources,
        "external": None,
        "configuration": {
            "sizes": [2 if smoke else N] * len(ROLES),
            "n": 2000,
            "alpha": 0.05,
            "seed": SMOKE if smoke else ROOT,
        },
        "schema": FIELDS,
        "status": "withheld with zero hit",
        "derivations": "paired diagnostics and independent control",
        "failure": "account",
        "gates": gates,
        "outputs": [x for group in members.values() for x in group],
        "machines": [shards.machine_type() if smoke else MACHINE],
        "statistics": {"coverage": "exact 99%", "width": "paired means"},
    }
    return shards.Plan(
        LABEL,
        regenerate.git_state()["head"],
        shards.canonical(spec),
        len(ROLES) if smoke else 200,
        tasks,
        tuple(sorted(rules.items())),
        "account",
    )


def parameters(law):
    p, g, response = {
        0: (0.25, 0.4, 0.65),
        2: (0.5, 0.5, 0.002),
        6: (0.012, 0.5, 0.02),
        7: (0.008, 0.5, 0.02),
    }[law]
    q = np.array(
        [[0.01, 0.3], [0.05, 0.01]]
        if law == 2
        else [[0.05, 0.05], [0.05, 0.22 if law == 0 else 0.9]]
    )
    return p, g, response, q


def truths(j):
    p, _, _, q = parameters(ROLES[j][0])
    b, u = q @ [1 - p, p]
    return {"mean": (b + u) / 2, "near": u - 0.99 * b, "dominant": u + 0.1 * b, "three": u - b}


def sample(t):
    rng = np.random.default_rng(shards.decode(t.request)["coordinates"])
    p, g, response, q = parameters(ROLES[int(t.cell)][0])
    w = rng.choice(2, 2000, p=[1 - p, p])
    a = rng.binomial(1, g, len(w))
    r = rng.binomial(1, np.where(a * w, response, 0.9))
    y = rng.binomial(1, q[a, w])
    return pd.DataFrame({"W": w, "A": a, "R": r, "Y": np.where(r, y, np.nan)})


FIELDS = (
    "cell",
    "i",
    "arm",
    "comparison",
    "cautions",
    "warnings",
    "status",
    "reason",
    "truth",
    "point",
    "std_error",
    "low",
    "high",
    "withheld",
    "covered",
    "reference_low",
    "reference_high",
    "would_cover",
)


def row(t, arm, notes, e, ref):
    truth = truths(int(t.cell))[arm]
    point, se, lo, hi, reason = mar_hidden.interval(e)
    left, right = (np.nan, np.nan) if ref is None else mar_hidden.interval(ref)[2:4]
    marks = (
        "|".join(sorted({c.code for c in e.cautions})) if hasattr(e, "cautions") else "unavailable"
    )
    return (
        t.cell,
        t.replicate,
        arm,
        comparison(t.cell, arm),
        marks,
        notes,
        "withheld" if reason else "shown",
        reason,
        truth,
        point,
        se,
        lo,
        hi,
        int(bool(reason)),
        int(lo <= truth <= hi),
        left,
        right,
        float(left <= truth <= right) if np.isfinite(left) else np.nan,
    )


def comparison(cell, arm):
    if ROLES[int(cell)][1] == 2:
        return "production"
    return "without_free" if arm == "dominant" else "without_replay"


def estimate(frame, three):
    def lr():
        return logistic_regression(C=1e6, max_iter=500)

    def ix():
        return make_pipeline(PolynomialFeatures(2, interaction_only=True), lr())

    if three:
        frame = frame.copy()
        frame.loc[(frame.A == 0) & (frame.index % 2 == 0), "A"] = 2
    try:
        return (
            TMLE(
                outcome_learner=ix(),
                missingness_learner=ix(),
                treatment_learner=lr(),
                cross_fit=False,
                n_folds=5,
                random_state=1,
                simultaneous=False,
                estimands=("ey",) if three else ("ey1", "ey0"),
            )
            .fit(frame, outcome="Y", treatment="A", delta="R", covariates=["W"])
            .single()
        )
    except ValueError as exc:
        if not mar_hidden.refused(exc):
            raise
        return exc


def pair(f, arm, control):
    if isinstance(f, Exception):
        return f, f
    names = ["ey[1.0]", "ey[0.0]", "ey[2.0]"] if arm == "three" else ["ey1", "ey0"]
    g = np.array(WEIGHTS[arm])

    def contrast():
        return f.contrast(lambda x: x @ g, names, gradient=lambda x: g.copy())

    e = contrast()
    if not e.supplies_inference:
        return e, e
    if arm == "dominant":
        from functools import partial

        with patch.object(
            hidden, "_linear_bound", partial(hidden._linear_bound, include_free=False)
        ):
            ref = contrast()
    else:
        ref = replace(e, _mar=None)
    return (ref, e) if control else (e, ref)


def fit(t, _):
    d = sample(t)
    control = ROLES[int(t.cell)][1] == 2
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        binary = estimate(d, False)
        three = None if control else estimate(d, True)
        pairs = {
            o.arm: pair(three if o.arm == "three" else binary, o.arm, control) for o in t.outputs
        }
        notes = "|".join(sorted({w.category.__name__ for w in caught}))
    return pd.DataFrame([row(t, k, notes, *v) for k, v in pairs.items()], columns=FIELDS)


def identify(r):
    require(tuple(r) == FIELDS, "schema")
    return shards.Output(LABEL, r["cell"], r["i"], r["arm"])


def validate(r):
    o = identify(r)
    j = int(o.cell)
    target = truths(j)[o.arm]
    w, h = reading.coverage(r, truth=target, sentinel="zero")
    require(
        all(isinstance(r[k], str) for k in ("status", "reason", "cautions", "warnings")), "strings"
    )
    require(
        r["status"] == ("withheld" if w else "shown") and bool(r["reason"]) == bool(w), "status"
    )
    require(np.isnan(r["std_error"]) if w else np.isfinite(r["point"]), "estimate")
    require(r["comparison"] == comparison(o.cell, o.arm), "comparison")
    a, b, c = r["reference_low"], r["reference_high"], r["would_cover"]
    require(
        np.isnan([a, b, c]).all()
        or (np.isfinite([a, b]).all() and a <= b and reading.bit(c) == int(a <= target <= b)),
        "reference",
    )
    if not w and np.isfinite(a):
        lo, hi = r["low"], r["high"]
        require((a <= lo <= hi <= b) if ROLES[j][1] == 2 else (lo <= a <= b <= hi), "nesting")
    return [(name(o.cell, o.arm), w, h)]


def expand(t, frame):
    require(frame["warnings"].nunique(dropna=False) == 1, "draw")
    return frame


def read(p, merged):
    return reading.read_merged(
        p, merged, identify=identify, validate=validate, direct=lambda t: t.outputs, expand=expand
    )


def verdict(rule, c, *, control):
    if rule == "report":
        return None
    require(c.n + c.k == N, "gate size")
    require(rule == "delivered_floor", "leg")
    return not c.k and ((c.h >= CUTOFF) != control)


def describe(frame, lost):
    n = len(frame) + lost
    hits = int(frame.covered.sum())
    limits = clopper_pearson(hits, n, confidence_level=0.99)
    shown = frame.loc[frame.withheld == 0]
    return {
        "requested": n,
        "hits": hits,
        "coverage": hits / n,
        "low99": limits.low,
        "high99": limits.high,
        "below": int((shown.high < shown.truth).sum()),
        "above": int((shown.low > shown.truth).sum()),
        "withheld": int(frame.withheld.sum()),
        "failed": lost,
        "bias": (shown.point - shown.truth).mean(),
        "mean_se": shown.std_error.mean(),
        "spread": shown.point.std(),
        "se_over_spread": shown.std_error.mean() / shown.point.std()
        if shown.point.std() > 0
        else np.nan,
    }


def widths(rows):
    for (cell, arm), g in rows.groupby(["cell", "arm"]):
        paired = g.loc[(g.withheld == 0) & g.reference_low.notna()]
        yield {
            "cell": cell,
            "arm": arm,
            "comparison": comparison(cell, arm),
            "pairs": len(paired),
            "mean_width": (paired.high - paired.low).mean(),
            "reference_width": (paired.reference_high - paired.reference_low).mean(),
            "reference_hits": int(paired.would_cover.sum()),
            "hits": int(paired.covered.sum()),
        }


def report(p, checked, out):
    rows = checked.rows
    rules = dict(p.rules)
    out.mkdir(parents=True)
    rows.to_parquet(out / "rows.parquet", index=False)
    checked.failures.to_csv(out / "failures.csv", index=False)
    losses = defaultdict(list)
    for r in reading.records(checked.failures):
        losses[r["group_id"].split("/")[1]].append(r["message"])
    summaries = []
    reasons = []
    red = [] if checked.failures.empty else ["unexpected failures"]
    for (cell, arm), g in rows.groupby(["cell", "arm"]):
        key = name(cell, arm)
        c = checked.counts[key]
        passes = verdict(rules[key], c, control=p.spec["gates"][key]["control"])
        if passes is False:
            red.append(key)
        label = str(WEIGHTS[arm])
        meta = {"cell": cell, "arm": arm, "output": label}
        summaries.append(
            dict(**meta, subset="all", **describe(g, c.k), rule=rules[key], passes=passes)
        )
        for field in ("warnings", "cautions"):
            for value, part in g.groupby(field):
                summaries.append(dict(**meta, subset=f"{field}={value}", **describe(part, 0)))
        for kind, values in (
            ("withheld", g.loc[g.withheld == 1, "reason"]),
            ("failed", losses[cell]),
        ):
            for reason, n in pd.Series(values, dtype=str).value_counts().items():
                reasons.append(dict(**meta, kind=kind, reason=reason, count=n))
    pd.DataFrame(summaries).to_csv(out / "coverage.csv", index=False)
    pd.DataFrame(reasons, columns=["cell", "arm", "output", "kind", "reason", "count"]).to_csv(
        out / "reasons.csv", index=False
    )
    width = pd.DataFrame(widths(rows))
    width["failed"] = width.cell.map(lambda x: len(losses[x]))
    width.to_csv(out / "widths.csv", index=False)
    shards.write(
        out / "manifest.json",
        {
            "commit": p.commit,
            "digest": p.digest,
            "mode": p.spec["mode"],
            "versions": p.spec["versions"],
            "sources": p.spec["sources"],
            "red": red,
            "files": {f.name: shards.sha(f) for f in out.iterdir()},
        },
    )
    return red


def execute(label, tasks, root, *, jobs):
    replication.fit_replicates(
        tasks,
        fit,
        n_jobs=jobs,
        label=label,
        implementation=LABEL,
        cell_of=lambda t: t.cell,
        replicate_of=lambda t: t.replicate,
        seed_of=lambda t: shards.decode(t.request)["seed"],
        scenarios_of=lambda t: ";".join(o.arm for o in t.outputs),
    )


def main():
    from functools import partial

    from tests.canonical.declared_run import outside

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "snapshot", "restore", "merge", "design"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=int, choices=range(1, 201))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    p = plan(args.smoke)
    root = outside(args.root, p.spec["mode"])
    print(p.commit, p.digest, len(p.tasks), len(p.spec["outputs"]), flush=True)
    if args.action == "design":
        return
    if args.action == "merge":
        out = outside(args.output, p.spec["mode"])
        require(not out.exists(), "destination")
        checked = read(p, shards.merge(p, [root / str(i) for i in range(1, p.total + 1)]))
        red = report(p, checked, out)
        if red:
            raise SystemExit(f"Red: {red}")
        return
    i = args.index
    require(i is not None and args.jobs > 0, "assignment")
    folder = root / str(i)
    if args.action == "run":
        print(
            shards.run(p, i, folder, seconds=1500, execute=partial(execute, jobs=args.jobs)),
            flush=True,
        )
    elif args.action == "snapshot":
        shards.snapshot(p, i, folder, outside(args.output, "snapshot"))
    else:
        shards.restore(p, i, folder, outside(args.output, "snapshot"))


if __name__ == "__main__":
    main()
