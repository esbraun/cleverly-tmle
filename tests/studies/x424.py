"""Coverage and discrimination for the binary attributable fraction. See x424.md."""

import csv
import hashlib
import json
import subprocess
import sys
import time
import warnings
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.estimators import TMLE
from cleverly.inference import _hidden
from cleverly.utils.quantiles import beta_quantile

R = 4000
laws = ("ordinary", "few", "reference", "few_slope", "extrap", "extrap_slope", "fold5", "initial")
controls = (3, 5, 7)


def design():
    k = 3724
    assert beta_quantile(0.005, k, R - k + 1) >= 0.92 > beta_quantile(0.005, k - 1, R - k + 2)
    p = binom.sf(k - 1, R, 0.95)
    c = binom.cdf(k - 1, R, 0.92)
    e = binom.cdf(k - 1, R, 0.602)
    f = binom.cdf(k - 1, R, 0.84)
    family = p**5 * c * e * f
    print(p, c, e, f, family, binom.sf(k - 1, R, 0.962))
    assert family >= 0.90
    return k


def lr():
    return LogisticRegression(C=1e6, max_iter=500)


def ix():
    return make_pipeline(PolynomialFeatures(2, interaction_only=True), lr())


def one(j, i, smoke):
    ref = j == 2
    extra = j >= 4
    rng = np.random.default_rng([42481979 if smoke else 42481973, j + 1, i, 17, 91])
    w = rng.binomial(1, 0.5 if extra else 0.25, 2000)
    a = rng.binomial(1, 0.5 if extra else 0.4, 2000)
    cell = (w == 1) & (a != int(ref))
    r = rng.binomial(
        1, np.where(cell, [0.65, 0.01, 0.007, 0.01, 0.002, 0.002, 0.002, 0.002][j], 0.9)
    )
    Q = (
        np.array([[0.01, 0.30], [0.05, 0.01]])
        if extra
        else (
            np.array([[0.05, 0.22], [0.10, 0.10]])
            if ref
            else np.array([[0.05, 0.05], [0.05, 0.22]])
        )
    )
    y = rng.binomial(1, Q[a, w])
    d = pd.DataFrame({"W": w, "A": a, "R": r, "Y": np.where(r, y, np.nan)})
    ctx = nullcontext()
    if j == 7:
        original = _hidden._ratio_inputs

        def initial(arm, natural, ratio, a):
            J, _K, _F, _D, p, r, t = original(arm, natural, ratio, a)
            U = arm.predictions[0][:, a]
            return J, natural.chances[0][:, a], U, U, p, r, t

        ctx = patch.object(_hidden, "_ratio_inputs", side_effect=initial)
    elif j in controls:
        ctx = patch.object(_hidden, "_ratio_reach", return_value=0.0)
    with warnings.catch_warnings(record=True) as ws, ctx as m:
        warnings.simplefilter("always")
        e = (
            TMLE(
                outcome_learner=ix(),
                treatment_learner=lr(),
                missingness_learner=ix(),
                cross_fit=j >= 6,
                n_folds=5,
                simultaneous=False,
                random_state=71,
                estimands=("par", "paf"),
            )
            .fit(d, outcome="Y", treatment="A", delta="R", covariates=["W"])
            .single()["paf"]
        )
        if j in controls:
            assert m.called
        l, h = e.ci
        assert np.isfinite([l, h, e.std_error]).all() and l <= h
    return [
        j,
        i,
        e.psi,
        e.std_error,
        l,
        h,
        r[cell].sum(),
        (r * y)[cell].sum(),
        str(e.inference),
        "|".join(sorted({z.category.__name__ for z in ws})),
    ]


def declared(o):
    from tests.canonical.declared_run import outside, thread_refusals
    from tests.diagnostics.rm18_shared import refusals

    reasons = (
        refusals(False, ("tests/studies/x424.py", "tests/studies/x424.md")) + thread_refusals()
    )
    if reasons:
        raise SystemExit("\n".join(reasons))
    return outside(o, "declared")


def run(o, s):
    o = declared(o)
    assert 1 <= s <= 8 and hasattr(_hidden, "_ratio_reach")
    for j in range(len(laws)):
        for b in range(s - 1, 40, 8):
            f = o / f"{j}-{b}.csv"
            if f.exists():
                continue
            tmp = f.with_suffix(".tmp")
            with tmp.open("w") as t:
                csv.writer(t).writerows(one(j, i, False) for i in range(b * 100, b * 100 + 100))
            tmp.replace(f)
            print(j, b, flush=True)


def merge(o):
    o = declared(o)
    k = design()
    files = list(o.glob("*/*.csv"))
    assert len(files) == 320
    d = pd.concat([pd.read_csv(f, header=None) for f in files], ignore_index=True)
    d.columns = ["j", "i", "psi", "se", "lo", "hi", "m", "events", "status", "warnings"]
    d = d.sort_values(["j", "i"])
    assert list(zip(d.j, d.i, strict=False)) == [(j, i) for j in range(len(laws)) for i in range(R)]
    assert np.isfinite(d.iloc[:, :8]).all().all() and (d.se > 0).all() and (d.lo <= d.hi).all()
    d["truth"] = np.where(
        d.j >= 4, 1 - 0.155 / 0.0925, np.where(d.j == 2, 1 - 0.0925 / 0.0955, 1 - 0.05 / 0.067)
    )
    d["below"] = d.hi < d.truth
    d["above"] = d.lo > d.truth
    d["hit"] = ~(d.below | d.above)
    d["width"] = d.hi - d.lo
    d["seen"] = np.select(
        [d.m == 0, d.events == 0, d.events == d.m], ["empty", "zeros", "ones"], "mixed"
    )
    d.to_parquet(o / "rows.parquet", index=False)
    groups = d.groupby(["j", "seen"]).agg(
        {
            "hit": ["size", "sum", "mean"],
            "below": "sum",
            "above": "sum",
            "width": ["mean", "median"],
        }
    )
    groups.to_csv(o / "agreement.csv")
    print(groups)
    v = d.groupby("j").agg(
        hits=("hit", "sum"),
        below=("below", "sum"),
        above=("above", "sum"),
        length=("width", "mean"),
        median=("width", "median"),
    )
    v["law"] = laws
    v["lower"] = [beta_quantile(0.005, h, R - h + 1) if h else 0.0 for h in v.hits]
    v["clear"] = (v.hits >= k) == ~v.index.isin(controls)
    v.to_csv(o / "verdicts.csv")
    print(v)
    source = Path(__file__)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    record = {
        "study": "x424",
        "commit": subprocess.check_output(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True
        ).strip(),
        "cells": list(laws),
        "replicates": R,
        "stream": 42481973,
        "gate": k,
        "study_module_sha256": {"tests/studies/x424.py": digest(source)},
        "criteria_sha256": digest(source.with_suffix(".md")),
        "artifacts": {
            name: digest(o / name) for name in ("rows.parquet", "agreement.csv", "verdicts.csv")
        },
    }
    (o / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    assert v.clear.all()


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "smoke":
        design()
        t = time.process_time()
        for j in range(len(laws)):
            for i in range(10):
                one(j, i, True)
            print(laws[j], time.process_time() - t, flush=True)
        seconds = time.process_time() - t
        print(seconds, seconds * 400 / 3600)
    elif mode == "run":
        run(Path(args[0]), int(args[1]))
    elif mode == "merge":
        merge(Path(args[0]))
    else:
        raise ValueError(mode)
