"""Independent binary attributable intervals. See x433.md."""

import csv
import hashlib
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import binom

from cleverly.exceptions import DataError
from cleverly.inference import _hidden, results
from cleverly.sensitivity.missingness import missingness_tilt
from cleverly.utils.quantiles import beta_quantile
from tests.studies.x424 import TMLE, ix, lr

R = 4800
names = ("par", "paf")
columns = [
    "j",
    "i",
    "key",
    "m",
    "e",
    "psi",
    "l",
    "u",
    "truth",
    "hook",
    "calls",
    "moves",
    "added",
    "omitted",
    "cautions",
    "warnings",
    "reason",
]


def sample(j, i, root):
    rng = np.random.default_rng([root, j + 1, i, 84, 39])
    p = [0.5, 0.5, 0.012, 0.012, 0.5, 0.012, 0.008][j]
    n = 2000
    w = rng.binomial(1, p, n)
    a = rng.binomial(1, 0.5, n)
    focal = a * w == 1
    r = rng.binomial(1, np.where(focal, 0.002 if p == 0.5 else 0.02, 0.9))
    q = np.where(focal, 0.9, 0.05)
    g = -1 if j == 2 else 0

    def M(x, y):
        return y * x + (1 - y) * expit(logit(x) + g)

    B = M(0.05, 0.9)
    O = B + p * 0.5 * (M(0.9, 0.02) - B)
    if p == 0.5:
        q = np.array([[0.01, 0.30], [0.05, 0.01]])[a, w]
        B, O = 0.155, 0.0925
    y = rng.binomial(1, q)
    d = pd.DataFrame({"W": w, "A": a, "R": r, "Y": np.where(r, y, np.nan)})
    return d, r[focal].sum(), (r * y)[focal].sum(), B, O


def fit(j, d):
    return (
        TMLE(
            outcome_learner=ix(),
            treatment_learner=lr(),
            missingness_learner=ix(),
            cross_fit=j not in (1, 3, 5, 6),
            n_folds=5,
            simultaneous=False,
            random_state=71,
            estimands=("par", "paf", "ey0", "ey_obs"),
        )
        .fit(d, outcome="Y", treatment="A", delta="R", covariates=["W"])
        .single()
    )


def one(j, i, smoke):
    data, m, e, b, o = sample(j, i, 433970124 if smoke else 433970123)
    original = results.attributable
    squared = _hidden._empty_squared
    counters = {k: np.zeros(5, dtype=int) for k in names}

    def instrument(x, *args, **kw):
        if (args[1].tilt is not None) != (j == 2) or kw.get("iid") is None:
            return original(x, *args, **kw)
        row = counters["paf" if x.scale == "fraction" else "par"]
        row[0] += 1
        if j in (4, 5):
            kw["iid"] = None
            row[4] += 1

        def measure(d, s, moved):
            extra = squared(d, s, moved)
            row[1] += 1
            row[2] += np.count_nonzero(d > 0)
            row[3] += np.count_nonzero(np.isfinite(extra) & (extra > d * d))
            return extra

        with patch.object(_hidden, "_empty_squared", measure):
            return original(x, *args, **kw)

    with (
        warnings.catch_warnings(record=True) as ws,
        patch.object(results, "attributable", instrument),
    ):
        warnings.simplefilter("always")
        try:
            f = fit(j, data)
        except DataError as exc:
            f = None
            failure = f"DataError: {exc}"
        if f is not None and j == 2:
            frame = (
                missingness_tilt(f, [-1.0], estimands=list(names)).to_frame().set_index("estimand")
            )
    notes = "|".join(sorted({w.category.__name__ for w in ws}))
    for key, truth in zip(names, (o - b, 1 - b / o), strict=True):
        reason = ""
        if f is None:
            reason = failure
        elif j == 2:
            status = frame.loc[key, "interval_status"]
            if status in ("diagnostic", "refused"):
                reason = f"{status}: {f[key].inference}"
        elif not f[key].supplies_inference:
            reason = str(f[key].inference)
        if reason:
            row = [j, i, key, m, e, np.nan, np.nan, np.nan, truth, *counters[key]]
            yield [*row, "unavailable", notes, reason]
            continue
        if j == 2:
            x = frame.loc[key]
            psi, lower, upper = x.psi, x.ci_lower, x.ci_upper
        else:
            psi = f[key].psi
            lower, upper = f[key].ci
        if not (np.isfinite([psi, lower, upper]).all() and lower < upper):
            raise ValueError((j, i, key, "invalid limits"))
        reasons = getattr(f[key], "cautions", None) if j != 2 else frame.loc[key].get("cautions")
        caution = (
            "unavailable" if reasons is None else "|".join(sorted(map(str, reasons))) or "silent"
        )
        yield [
            j,
            i,
            key,
            m,
            e,
            psi,
            lower,
            upper,
            truth,
            *counters[key],
            caution,
            notes,
            "",
        ]


def design():
    m = np.arange(1, R + 1)
    k = binom.isf(0.005, m, 0.92) + 1
    loss = 0.0
    for p in (0.0005, 0.00012):
        prob = binom.pmf(m, R, (1 - p) ** 2000)
        ok = binom.sf(k - 1, m, 0.95)
        sub = prob @ ok
        control = prob @ binom.cdf(k - 1, m, 0.92)
        loss += 4 * ((1 - sub) + (1 - ok[-1])) + 1 - control
        print(prob @ m, sub, ok[-1], control)
    print(k[-1], 1 - loss)
    assert loss < 0.1


def check_hooks(j, rows):
    """Require a live path across the cell for this target, including omission controls."""
    totals = rows[["hook", "calls", "moves", "added", "omitted"]].sum()
    if totals.hook <= 0:
        raise ValueError("no paired inputs")
    if j in (4, 5):
        if totals.omitted != totals.hook or totals.calls or totals.moves or totals.added:
            raise ValueError("incomplete omission")
    elif totals.omitted or min(totals.calls, totals.moves, totals.added) <= 0:
        raise ValueError("no active noise")


def verdict(j, key, group, n, hits, missing=0):
    gate = (j < 4 and group in ("all", "empty")) or (
        group == "empty" and (j, key) in ((4, "paf"), (5, "par"))
    )
    score = hits + missing if gate and j in (4, 5) else hits
    low = beta_quantile(0.005, score, n - score + 1) if score else 0.0
    return low, gate, n > 0 and ((low >= 0.92) == (j < 4)) if gate else None


def summary(d):
    out = []
    for (j, key), x in d.groupby(["j", "key"]):
        check_hooks(j, x)
        for tag, y in (
            ("all", x),
            ("empty", x[x.m == 0]),
            ("seen", x[x.m > 0]),
            ("mixed", x[(x.e > 0) & (x.e < x.m)]),
        ):
            for group, rows in ((tag, y), (tag + "_silent", y[y.cautions == "silent"])):
                n = len(rows)
                hits = int(rows.truth.between(rows.l, rows.u).sum())
                missing = int((rows.reason != "").sum())
                low, gate, ok = verdict(j, key, group, n, hits, missing)
                w = rows.u - rows.l
                out.append(
                    [
                        j,
                        key,
                        group,
                        n,
                        hits,
                        hits / n if n else np.nan,
                        missing,
                        low,
                        sum(rows.u < rows.truth),
                        sum(rows.l > rows.truth),
                        w.mean(),
                        w.median(),
                        w.quantile(0.95),
                        gate,
                        ok,
                    ]
                )
    return pd.DataFrame(
        out,
        columns=[
            "j",
            "key",
            "group",
            "n",
            "hits",
            "coverage",
            "missing",
            "low",
            "below",
            "above",
            "mean",
            "median",
            "p95",
            "gate",
            "ok",
        ],
    )


def read_blocks(o):
    paths = {o / str(b % 8 + 1) / f"{j}-{b}.csv": (j, b) for j in range(7) for b in range(R // 100)}
    if set(o.glob("*/*.csv")) != set(paths):
        raise ValueError("missing or unexpected block")
    fields = ["psi", "l", "u"]
    parts = []
    for path, (j, b) in paths.items():
        frame = pd.read_csv(
            path,
            header=None,
            keep_default_na=False,
            na_values={columns.index(k): ["", "nan"] for k in fields},
            float_precision="round_trip",
        )
        frame.columns = columns
        if list(zip(frame.j, frame.i, frame.key, strict=True)) != [
            (j, i, k) for i in range(100 * b, 100 * b + 100) for k in names
        ]:
            raise ValueError(path.name)
        parts.append(frame)
    d = pd.concat(parts, ignore_index=True)
    valid = d.reason == ""
    numeric = d.drop(columns=[*fields, "key", "cautions", "warnings", "reason"])
    if not (
        d.loc[~valid, fields].isna().all().all()
        and np.isfinite(d.loc[valid, fields]).all().all()
        and np.isfinite(numeric).all().all()
        and (d.l[valid] < d.u[valid]).all()
    ):
        raise ValueError("invalid readings")
    return d


def declared(o):
    from tests.canonical.declared_run import outside, thread_refusals
    from tests.diagnostics.rm18_shared import refusals

    reasons = (
        refusals(False, ("tests/studies/x433.py", "tests/studies/x433.md", "tests/studies/x424.py"))
        + thread_refusals()
    )
    if reasons:
        raise SystemExit("\n".join(reasons))
    return outside(o, "declared")


def run(o, s):
    o = declared(o)
    assert 1 <= s <= 8
    for j in range(7):
        for b in range(s - 1, R // 100, 8):
            p = o / f"{j}-{b}.csv"
            if p.exists():
                continue
            t = p.with_suffix(".tmp")
            with t.open("w", encoding="utf8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(
                    x for i in range(100 * b, 100 * b + 100) for x in one(j, i, False)
                )
            t.replace(p)
            print(p.name, flush=True)


def merge(o):
    o = declared(o)
    design()
    d = read_blocks(o)
    d.to_parquet(o / "rows.parquet", index=False)
    v = summary(d)
    v.to_csv(o / "summary.csv", index=False)
    source = Path(__file__)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    record = {
        "study": "x433",
        "commit": subprocess.check_output(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True
        ).strip(),
        "replicates": R,
        "stream": 433970123,
        "cells": list(range(7)),
        "study_module_sha256": {
            f"tests/studies/{p.name}": digest(p) for p in (source, source.with_name("x424.py"))
        },
        "criteria_sha256": digest(source.with_suffix(".md")),
        "artifacts": {name: digest(o / name) for name in ("rows.parquet", "summary.csv")},
    }
    (o / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print(v[v.gate])
    assert v.gate.sum() == 18 and v[v.gate].ok.all()


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "smoke":
        design()
        start = time.process_time()
        rows = []
        for j in range(7):
            rows.extend(x for i in range(400) for x in one(j, i, True))
            print(j, time.process_time() - start, flush=True)
        table = summary(pd.DataFrame(rows, columns=columns))
        print(table[table.gate])
    elif mode == "run":
        run(Path(args[0]), int(args[1]))
    elif mode == "merge":
        merge(Path(args[0]))
    else:
        raise ValueError(mode)
