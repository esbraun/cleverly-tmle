"""Paired empty-group risk confirmation. See x441.md for the frozen design."""

import argparse
import warnings
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.estimators import TMLE
from cleverly.inference import _hidden as hidden
from tests.canonical import regenerate
from tests.studies import mar_hidden
from tests.studies.evidence import reading, replication, shards
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.shards import require

ROOT = 441725681
SMOKE = 441725683
SIZES = (16000,) * 5 + (4000,) * 2
ARMS = ("ey0", "ey1", "ate", "rr", "or", "natural", "par", "paf")
CUTOFF = 14809
LABEL = "x441"
MACHINE = "c3d-standard-8"


def arms(j):
    return ARMS + (("old_ey1",) if j == 0 else ("old_ey0", "old_ey1") if j >= 5 else ())


def task(j, i, smoke):
    root = SMOKE if smoke else ROOT
    req = {
        "coordinates": [root, j + 1, i, 441, 2],
        "phase": "confirmation",
        "stream": LABEL,
        "recipe": "default_rng",
        "seed": root,
        "options": {"folds": j in (3, 4), "grouped": j == 2},
        "scenarios": arms(j),
    }
    return shards.Task(
        LABEL,
        str(j),
        i,
        shards.canonical(req),
        tuple(shards.Output(LABEL, str(j), i, k) for k in arms(j)),
        1 + (i if smoke else i // 100) % 8,
    )


def name(cell, arm):
    return f"{cell}/{arm}"


def plan(smoke):
    tasks = tuple(task(j, i, smoke) for j, n in enumerate(SIZES) for i in range(16 if smoke else n))
    members = defaultdict(list)
    for t in tasks:
        for o in t.outputs:
            members[name(o.cell, o.arm)].append([LABEL, o.cell, o.replicate, o.arm])
    gates = {}
    rules = {}
    for k, ids in members.items():
        rule = "report"
        if not smoke:
            if k == "0/old_ey1":
                rule = "worst_upper"
            elif k in {name(str(j), "ey1") for j in range(5)}:
                rule = "delivered_floor"
        rules[k] = rule
        gates[k] = {
            "population": "requested",
            "indicator": "covered",
            "status": "withheld",
            "sentinel": "zero",
            "members": ids,
            "legs": {} if rule == "report" else {rule: CUTOFF},
        }
    sources = {
        p: shards.sha(regenerate.ROOT / p)
        for p in (
            "tests/studies/x441.py",
            "tests/studies/x441.md",
            "tests/studies/mar_hidden.py",
            "tests/studies/evidence/shards.py",
            "tests/studies/evidence/reading.py",
            "src/cleverly/inference/_hidden.py",
            "uv.lock",
        )
    }
    spec = {
        "study": LABEL,
        "implementation": LABEL,
        "mode": "smoke" if smoke else "declared",
        "cap": 16 if smoke else None,
        "versions": regenerate.python_versions(),
        "inputs": {},
        "sources": sources,
        "external": None,
        "configuration": {
            "sizes": [16] * 7 if smoke else SIZES,
            "n": 2000,
            "alpha": 0.05,
            "seed": SMOKE if smoke else ROOT,
        },
        "schema": FIELDS,
        "status": "withheld with zero hit",
        "derivations": "same-solve control",
        "failure": "account",
        "gates": gates,
        "outputs": [x for group in members.values() for x in group],
        "machines": [shards.machine_type() if smoke else MACHINE],
        "statistics": {"coverage": "exact 99%", "width": "paired linear quantiles"},
    }
    return shards.Plan(
        LABEL,
        regenerate.git_state()["head"],
        shards.canonical(spec),
        8,
        tasks,
        tuple(sorted(rules.items())),
        "account",
    )


def share(j):
    return 0.008 if j in (1, 4) else 0.012


def truths(j):
    if j < 5:
        b, u = 0.05, 0.05 + 0.85 * share(j)
        o = (b + u) / 2
    else:
        b, u, o = mar_hidden.truths[j - 5]
    return dict(
        zip(
            ARMS,
            (b, u, u - b, u / b, u * (1 - b) / (b * (1 - u)), b / o, o - b, 1 - b / o),
            strict=True,
        )
    )


def sample(t):
    j = int(t.cell)
    rng = np.random.default_rng(shards.decode(t.request)["coordinates"])
    n = 2000
    if j < 5:
        w = rng.binomial(1, share(j), n)
        a = rng.binomial(1, 0.5, n)
        focal = (w * a) == 1
        r = rng.binomial(1, np.where(focal, 0.02, 0.9))
        y = rng.binomial(1, np.where(focal, 0.9, 0.05))
        observed = np.unique(y[focal & (r == 1)])
        subset = ("empty", "homogeneous", "mixed")[len(observed)]
        d = pd.DataFrame({"W": w})
    else:
        w, v, z = rng.normal(size=(3, n))
        a = rng.binomial(1, expit(-0.3 + (0.9 if j == 6 else 0.4) * w - 0.3 * z))
        r = rng.binomial(1, expit((0.9 + 0.8 * v if j == 6 else 1.6 + 0.3 * v) - 0.3 * a))
        y = rng.binomial(1, expit(-3.2 + 0.6 * w + 0.4 * v + 0.5 * a))
        subset = "smooth"
        d = pd.DataFrame({"W": w, "V": v, "T": z})
    return d.assign(A=a, R=r, Y=np.where(r, y, np.nan), Z=np.arange(n) // 4), subset


def replay(e):
    """Retain the fitted estimate and all earlier floors. Remove only the extra maximum."""
    if isinstance(e, Exception) or e._mar is None or not e.supplies_inference:
        return e
    m = e._mar
    require(m.kind == "level", "replay")
    with patch.object(hidden, "_empty_radius", lambda d, *_: np.zeros_like(d)):
        gross = hidden._mar_bound(
            m.first, m.second, m.kind, e.alpha, m.pooled, e._range_scale() is not None
        )
    old = replace(e, _mar=replace(m, gross=gross))
    require(old.psi == e.psi and old.inference == e.inference and old._added <= e._added, "replay")
    return old


FIELDS = (
    "cell",
    "i",
    "arm",
    "subset",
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


def row(t, arm, subset, notes, e, ref):
    truth = truths(int(t.cell))[arm.removeprefix("old_")]
    point, se, lo, hi, reason = mar_hidden.interval(e)
    left, right = (np.nan, np.nan) if ref is None else mar_hidden.interval(ref)[2:4]
    marks = (
        "|".join(sorted({c.code for c in e.cautions})) if hasattr(e, "cautions") else "unavailable"
    )
    return (
        t.cell,
        t.replicate,
        arm,
        subset,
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


def fit(t, _):
    j = int(t.cell)
    d, subset = sample(t)

    def lr():
        return LogisticRegression(C=1e6, max_iter=500)

    def learner():
        return make_pipeline(PolynomialFeatures(2, interaction_only=True), lr()) if j < 5 else lr()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            f = (
                TMLE(
                    outcome_learner=learner(),
                    treatment_learner=lr(),
                    missingness_learner=learner(),
                    cross_fit=j in (3, 4),
                    n_folds=5,
                    simultaneous=False,
                    random_state=71,
                    estimands=("ey0", "ey1", "ey_obs", "ate", "rr", "or", "par", "paf"),
                )
                .fit(
                    d,
                    outcome="Y",
                    treatment="A",
                    delta="R",
                    covariates=["W"] if j < 5 else ["W", "V", "T"],
                    **({"id": "Z"} if j == 2 else {}),
                )
                .single()
            )
        except ValueError as exc:
            if not mar_hidden.refused(exc):
                raise
            es = dict.fromkeys(ARMS, exc)
        else:
            es = {k: f[k] for k in ARMS if k != "natural"}
            try:
                es["natural"] = f.ratio("ey0", "ey_obs", kind="rr")
            except ValueError as exc:
                if not mar_hidden.refused(exc):
                    raise
                es["natural"] = exc
        for k in arms(j)[len(ARMS) :]:
            es[k] = replay(es[k[4:]])
        notes = "|".join(sorted({w.category.__name__ for w in caught}))
    rows = [row(t, k, subset, notes, es[k], es.get("old_" + k)) for k in arms(j)]
    return pd.DataFrame(rows, columns=FIELDS)


def identify(r):
    require(tuple(r) == FIELDS, "schema")
    return shards.Output(LABEL, r["cell"], r["i"], r["arm"])


def validate(r):
    o = identify(r)
    j = int(o.cell)
    target = truths(j)[o.arm.removeprefix("old_")]
    w, h = reading.coverage(r, truth=target, sentinel="zero")
    require(
        all(isinstance(r[k], str) for k in ("status", "reason", "cautions", "warnings", "subset")),
        "strings",
    )
    require(
        r["status"] == ("withheld" if w else "shown")
        and (bool(r["reason"].strip()) if w else r["reason"] == ""),
        "status",
    )
    require((np.isnan(r["std_error"]) if w else np.isfinite(r["point"])), "estimate")
    require(r["subset"] in (("empty", "homogeneous", "mixed") if j < 5 else ("smooth",)), "subset")
    a, b, c = r["reference_low"], r["reference_high"], r["would_cover"]
    if "old_" + o.arm not in arms(j):
        require(np.isnan([a, b, c]).all(), "unpaired reference")
    require(
        np.isnan([a, b, c]).all()
        or (np.isfinite([a, b]).all() and a <= b and reading.bit(c) == int(a <= target <= b)),
        "reference",
    )
    return [(name(o.cell, o.arm), w, h)]


def expand(t, frame):
    require(
        frame["subset"].nunique(dropna=False) == 1 and frame["warnings"].nunique(dropna=False) == 1,
        "draw",
    )
    for k in arms(int(t.cell))[len(ARMS) :]:
        new = frame.loc[frame.arm == k[4:]].iloc[0]
        old = frame.loc[frame.arm == k].iloc[0]
        require(
            np.array_equal(
                [new.reference_low, new.reference_high, new.point],
                [old.low, old.high, old.point],
                equal_nan=True,
            ),
            "reference",
        )
        if not old.withheld and not new.withheld:
            require(new.low <= old.low <= old.high <= new.high, "nesting")
    return frame


def read(p, merged):
    return reading.read_merged(
        p, merged, identify=identify, validate=validate, direct=lambda t: t.outputs, expand=expand
    )


def verdict(rule, c):
    if rule == "report":
        return None
    require(c.n + c.k == 16000, "gate size")
    if rule == "delivered_floor":
        return c.h >= CUTOFF
    require(rule == "worst_upper", "leg")
    return c.h + c.w + c.k < CUTOFF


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
    for j in ("5", "6"):
        for arm in ("ey0", "ey1"):
            g = rows.loc[rows.cell == j].set_index("i")
            a = g.loc[g.arm == arm].sort_index()
            b = g.loc[g.arm == "old_" + arm].sort_index()
            length = b.high - b.low
            shown = (a.withheld == 0) & (b.withheld == 0)
            ratios = (a.high - a.low)[shown & (length > 0)] / length[shown & (length > 0)]
            yield {
                "cell": j,
                "arm": arm,
                "pairs": len(ratios),
                "median": ratios.quantile(0.5),
                "p95": ratios.quantile(0.95),
                "new_missing": int(a.withheld.sum()),
                "old_only_missing": int(((a.withheld == 0) & (b.withheld == 1)).sum()),
                "zero_width": int((shown & (length == 0)).sum()),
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
    red = []
    for (cell, arm), g in rows.groupby(["cell", "arm"]):
        key = name(cell, arm)
        c = checked.counts[key]
        passes = verdict(rules[key], c)
        if passes is False:
            red.append(key)
        label = {"natural": "natural-course ratio b/o", "rr": "RR u/b"}.get(arm, arm)
        meta = {"cell": cell, "arm": arm, "output": label}
        summaries.append(
            dict(**meta, subset="all", **describe(g, c.k), rule=rules[key], passes=passes)
        )
        for field in ("subset", "cautions"):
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
    parser.add_argument("--index", type=int, choices=range(1, 9))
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
        checked = read(p, shards.merge(p, [root / str(i) for i in range(1, 9)]))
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
