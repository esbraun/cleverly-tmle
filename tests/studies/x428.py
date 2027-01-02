"""Coverage of clustered binary attributable intervals. See x428.md."""

import csv
import hashlib
import json
import subprocess
import sys
import time
import warnings
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.estimators import TMLE
from cleverly.exceptions import DataError
from cleverly.inference import _hidden as H
from cleverly.utils.quantiles import beta_quantile


def data(law, design, seed):
    rng = np.random.default_rng(seed)
    size = {"mixed": 4, "shared": 4}.get(design, 1)
    n = 2000 // size
    w = rng.binomial(1, 0.25, n)
    a = rng.binomial(1, 0.4, n)
    ref = law == "ref_p2"
    group = (w == 1) & (a == int(not ref))
    q = np.where(group, 0.22, np.where(ref & (a == 1), 0.1, 0.05))
    pi = {"few": 0.01, "ordinary": 0.65, "ref_p2": 0.007}[law]
    r = rng.binomial(1, np.where(group, pi, 0.9))
    y = np.where(r, rng.binomial(1, q), np.nan)
    d = pd.DataFrame({"A": a, "W": w, "R": r, "Y": y, "Z": np.arange(n)})
    d = d.iloc[np.repeat(np.arange(n), size)].reset_index(drop=True)
    if design == "mixed":
        d["Y"] = np.where(d.R, rng.binomial(1, np.repeat(q, 4)), np.nan)
    if design in ("ids", "jk"):
        d.Z = np.arange(n) // {"ids": 4, "jk": 50}[design]
    b, e = (0.0925, 0.1) if ref else (0.05, 0.0925)
    o = 0.6 * b + 0.4 * e
    return d, dict(
        par=o - b,
        paf=1 - b / o,
        ate=e - b,
        ey1=e,
        ey0=b,
        ey_obs=o,
        rr=e / b,
        **{"or": e * (1 - b) / (b * (1 - e))},
    )


def fit(d, keys, design="ids", opts=None, **kw):
    def lr():
        return LogisticRegression(C=1e6, max_iter=500)

    def ix():
        return make_pipeline(PolynomialFeatures(2, interaction_only=True), lr())

    args = dict(delta="R", outcome="Y", treatment="A", covariates=["W"], **kw)
    if design == "jk":
        from cleverly.data import CausalData
        from cleverly.data.replicates import ReplicateDesign

        cols = tuple(f"w{i}" for i in range(40))
        for i, col in enumerate(cols):
            d[col] = (i != d.Z) * (40 / 39)
        d = CausalData.from_frame(
            d, replicates=ReplicateDesign(cols, "JK1", combined=False), **args
        )
        args = {}
    return (
        TMLE(
            outcome_learner=ix(),
            treatment_learner=lr(),
            missingness_learner=ix(),
            **dict({"cross_fit": False}, **(opts or {})),
            simultaneous=False,
            random_state=791428,
            estimands=tuple(keys),
        )
        .fit(d, **args)
        .single()
    )


@lru_cache(None)
def truth(rate, poor):
    h, p = np.polynomial.hermite.hermgauss(48)
    h = h * np.sqrt(2)
    p = p / np.sqrt(np.pi)
    g = expit(-0.3 + (0.9 if poor else 0.4) * h[:, None] - 0.3 * h) @ p
    v = 0.6 * h[:, None] + np.sqrt(0.52) * h
    k = brentq(lambda a: p @ expit(a + v) @ p - rate, -12, 5)
    return k, p @ ((1 - g) * (expit(k + v) @ p) + g * (expit(k + v + 0.5) @ p))


def ordinary(name, seed):
    clusters, percent, poor = map(int, name.split("_"))
    rng = np.random.default_rng(seed)
    z = np.arange(2000) // (2000 // clusters)
    x = rng.normal(size=clusters)[z]
    w, v = rng.normal(size=(2, 2000))
    e = 0.6 * rng.normal(size=clusters)[z]
    b = percent / 100
    k, o = truth(b, poor)
    a = rng.binomial(1, expit(-0.3 + (0.9 if poor else 0.4) * x - 0.3 * v))
    r = rng.binomial(1, expit((0.9 if poor else 1.6) + (0.8 if poor else 0.3) * w - 0.3 * a))
    y = rng.binomial(1, expit(k + 0.6 * x + 0.4 * w + 0.5 * a + e))
    d = pd.DataFrame({"W": x, "X": w, "V": v, "Z": z, "A": a, "R": r, "Y": np.where(r, y, np.nan)})
    return d, b, o


def logistic(d, keys):
    def lr():
        return LogisticRegression(C=1e6, max_iter=500)

    return (
        TMLE(
            outcome_learner=lr(),
            treatment_learner=lr(),
            missingness_learner=lr(),
            cross_fit=False,
            random_state=791428,
            simultaneous=False,
            estimands=keys,
        )
        .fit(d, outcome="Y", treatment="A", delta="R", covariates=["W", "X", "V"], id="Z")
        .single()
    )


R, K = 4000, 3724
laws = ["ordinary", "few", "ref_p2", "shared", "mixed", "jk", "extrap"]
cells = laws + laws[1:] + ["extrap", "cost", "small12", "small12"]
# Cell 15 sits near .937 for the PAF, so it needs more fits than the others.
SIZES = [12000 if j == 15 else R for j in range(len(cells))]
K15 = 11117


def interval(hits, n):
    """Two-sided 99% Clopper-Pearson limits."""
    if not n:
        return np.nan, np.nan
    return (
        beta_quantile(0.005, hits, n - hits + 1) if hits else 0.0,
        beta_quantile(0.995, hits + 1, n - hits) if hits < n else 1.0,
    )


def design():
    assert beta_quantile(0.005, K, R - K + 1) >= 0.92 > beta_quantile(0.005, K - 1, R - K + 2)
    large = SIZES[15]
    assert beta_quantile(0.005, K15, large - K15 + 1) >= 0.92
    assert beta_quantile(0.005, K15 - 1, large - K15 + 2) < 0.92
    p = binom.sf(K - 1, R, 0.95)
    # Screened rate of the PAF in cell 15, and of PAF fits without a responder in 13.
    q = binom.sf(K15 - 1, large, 0.937)
    c = binom.cdf(K - 1, R, 0.90)
    e = round(R * 0.9995**2000)
    e0 = int(binom.ppf(0.995, e, 0.92)) + 1
    m = binom.cdf(e0 - 1, e, 0.85)
    # Illustrate power conditional on the screening frequency, never gate on this size.
    n = round(R * 1011 / 1360)
    k = int(binom.ppf(0.995, n, 0.92)) + 1
    assert interval(k, n)[0] >= 0.92 > interval(k - 1, n)[0]
    family = (
        1
        - 10 * (1 - p)
        - 2 * (1 - binom.sf(K - 1, R, 0.946))
        - 2 * (1 - q)
        - 11 * (1 - c)
        - (1 - m)
        - (1 - binom.sf(e0 - 1, e, 0.98))
        - 2 * binom.cdf(k - 1, n, 0.95)
        - 2 * binom.sf(k - 1, n, 0.90)
    )
    print("conditional mixed example", n, k)
    print(p, q, c, m, family)
    assert family >= 0.999
    return family


def one(j, i, smoke):
    name = cells[j]
    off = 7 <= j <= 12
    seed = [42881917 if smoke else 42881923, j + 1, i, 981, 61]
    kind = name if name in ("shared", "mixed", "jk") else "ids"
    law = name if name in ("ordinary", "ref_p2") else "few"
    opts = {}
    if name == "cost":
        d, b, o = ordinary("200_5_1", seed)
        t = {"par": o - b, "paf": 1 - b / o}
    elif name == "small12":
        rng = np.random.default_rng(seed)
        w = rng.binomial(1, 0.012, 2000)
        a = rng.binomial(1, 0.5, 2000)
        r = rng.binomial(1, np.where(a * w, 0.02, 0.9))
        y = rng.binomial(1, np.where(a * w, 0.9, 0.05))
        d = pd.DataFrame(
            {"A": a, "W": w, "R": r, "Y": np.where(r, y, np.nan), "Z": np.arange(2000) // 4}
        )
        t = {"par": 0.0051, "paf": 1 - 0.05 / 0.0551}
    elif name == "extrap":
        rng = np.random.default_rng(seed)
        w, a = rng.binomial(1, 0.5, (2, 2000))
        r = rng.binomial(1, np.where(a * w, 0.002, 0.9))
        y = rng.binomial(1, np.array([[0.01, 0.30], [0.05, 0.01]])[a, w])
        d = pd.DataFrame(
            {"A": a, "W": w, "R": r, "Y": np.where(r, y, np.nan), "Z": np.arange(2000) // 4}
        )
        t = {"par": -0.0625, "paf": 1 - 0.155 / 0.0925}
        opts = {"cross_fit": True, "n_folds": 5}
    else:
        d, t = data(law, kind, seed)
    f = d[(d.W == 1) & (int(law != "ref_p2") == d.A) & (d.R == 1)]
    ctx = nullcontext()
    if off:
        ctx = patch.object(H, "_cluster_bound", return_value=0.0)
    if j in (13, 16):
        ctx = patch.object(H, "_empty_squared", return_value=0.0)
    with warnings.catch_warnings(record=True) as ws, ctx as mock:
        warnings.simplefilter("always")
        keys = ["par", "paf"]
        try:
            result = logistic(d, keys) if j == 14 else fit(d, keys, kind, opts, id="Z")
        except DataError as exc:
            result = None
            failure = f"DataError: {exc}"
        for k in ("par", "paf"):
            x = None if result is None else result[k]
            notes = "|".join(sorted({w.category.__name__ for w in ws}))
            hook = int(j in (13, 16) and mock is not None and mock.called)
            clusters = f.Z.nunique() if j != 14 else -1
            outcomes = f.Y.nunique() if j != 14 else -1
            if x is None or not x.supplies_inference:
                reason = failure if result is None else str(x.inference)
                row = [j, i, k, *([np.nan] * 4), t[k], 0, clusters, outcomes]
                yield [*row, np.nan, "unavailable", notes, np.nan, hook, reason]
                continue
            l, h = x.ci
            assert np.isfinite([x.psi, x.std_error, l, h]).all() and l <= h
            if off:
                assert mock.called and not x._added
            reasons = "|".join(sorted(str(c) for c in getattr(x, "cautions", ())))
            if not hasattr(x, "cautions"):
                reasons = "unavailable"
            cost = np.sqrt(1 + x._added / x.variance) if j == 14 else 1.0
            yield [
                j,
                i,
                k,
                x.psi,
                x.std_error,
                l,
                h,
                t[k],
                int(l <= t[k] <= h),
                clusters,
                outcomes,
                x._added,
                reasons,
                notes,
                cost,
                hook,
                "",
            ]


def declared(o):
    from tests.canonical.declared_run import outside, thread_refusals
    from tests.diagnostics.rm18_shared import refusals

    reasons = (
        refusals(False, ("tests/studies/x428.py", "tests/studies/x428.md")) + thread_refusals()
    )
    if reasons:
        raise SystemExit("\n".join(reasons))
    return outside(o, "declared")


def run(o, s):
    o = declared(o)
    assert 1 <= s <= 8 and hasattr(H, "_cluster_bound") and hasattr(H, "_empty_squared")
    for j in range(len(cells)):
        for b in range(s - 1, SIZES[j] // 100, 8):
            p = o / f"{j}-{b}.csv"
            if p.exists():
                continue
            tmp = p.with_suffix(".tmp")
            with tmp.open("w") as f:
                for i in range(b * 100, b * 100 + 100):
                    csv.writer(f).writerows(one(j, i, False))
            tmp.replace(p)
            print(j, b, flush=True)


def line(j, key):
    """The count a cell must reach, or none where a subset or nothing decides."""
    if j in (4, 10, 14) or (j, key) in ((13, "par"), (13, "paf"), (16, "paf")):
        return None
    return K15 if j == 15 else K


def verdict(j, key, group, *, empty=False):
    """Score missing intervals against the direction required by each gate."""
    gated = group
    empty = empty or (j == 13 and key == "paf")
    subset = j in (4, 10) or empty
    if empty:
        gated = group[group.clusters == 0]
        assert len(gated) > 0
    if j in (4, 10):
        gated = group[(group.clusters == 0) | (group.outcomes <= 1)]
        assert len(gated) > 0
    hits = int(gated.hit.sum())
    missing = int((gated.reason != "").sum()) if "reason" in gated else 0
    production = j < 7 or j == 15
    reporting = j == 14 or (j == 13 and key == "par") or (j == 16 and key == "paf")
    score = hits if production or reporting else hits + missing
    lower, upper = interval(score, len(gated))
    meets = lower >= 0.92 if subset else score >= (line(j, key) or K)
    return {
        "j": j,
        "target": key,
        "subset": "none" if empty else "mixed" if subset else "all",
        "missing": missing,
        "score": score,
        "n": len(gated),
        "hits": hits,
        "lower": lower,
        "upper": upper,
        "reporting": reporting,
        "clear": reporting or (meets == production),
    }


def merge(o):
    o = declared(o)
    design()
    files = list(o.glob("*/*.csv"))
    assert len(files) == sum(SIZES) // 100
    d = pd.concat(
        [
            pd.read_csv(
                p,
                header=None,
                keep_default_na=False,
                na_values=["nan"],
                float_precision="round_trip",
            )
            for p in files
        ],
        ignore_index=True,
    )
    d.columns = [
        "j",
        "i",
        "target",
        "psi",
        "se",
        "lo",
        "hi",
        "truth",
        "hit",
        "clusters",
        "outcomes",
        "added",
        "cautions",
        "warnings",
        "cost",
        "hook",
        "reason",
    ]
    d = d.sort_values(["j", "i", "target"]).reset_index(drop=True)
    assert len(d) == 2 * sum(SIZES)
    assert np.array_equal(d.j, np.repeat(np.arange(len(cells)), 2 * np.array(SIZES)))
    assert np.array_equal(d.i, np.concatenate([np.repeat(np.arange(n), 2) for n in SIZES]))
    assert np.array_equal(d.target, np.tile(["paf", "par"], sum(SIZES)))
    valid = d.reason == ""
    fields = ["psi", "se", "lo", "hi", "added", "cost"]
    assert d.loc[~valid, fields].isna().all().all()
    assert np.isfinite(d.loc[valid, fields]).all().all()
    assert np.isfinite(d[["truth", "clusters", "outcomes", "hook"]]).all().all()
    assert (d.se[valid] > 0).all() and (d.lo[valid] <= d.hi[valid]).all()
    assert (d.loc[valid & d.j.between(7, 12), "added"] == 0).all()
    for j in (13, 16):
        assert d.loc[d.j == j, "hook"].sum() > 0
    d["below"] = d.hi < d.truth
    d["above"] = d.lo > d.truth
    assert (d.hit == (valid & ~(d.below | d.above))).all()
    assert (d.outcomes.iloc[::2].to_numpy() == d.outcomes.iloc[1::2].to_numpy()).all()
    assert (d.clusters.iloc[::2].to_numpy() == d.clusters.iloc[1::2].to_numpy()).all()
    focal = d[d.j != 14]
    assert focal.outcomes.isin([0, 1, 2]).all() and (focal.clusters >= 0).all()
    assert ((focal.clusters == 0) == (focal.outcomes == 0)).all()
    d["width"] = d.hi - d.lo
    d.to_parquet(o / "rows.parquet", index=False)
    reports = []
    decisions = []
    for (j, key), g in d.groupby(["j", "target"]):
        decisions.append(verdict(j, key, g))
        if (j, key) == (6, "paf"):
            decisions.append(verdict(6, "paf", g, empty=True))
        for label, v in (
            ("all", g),
            ("none", g[g.outcomes == 0]),
            ("agree", g[g.outcomes == 1]),
            ("both", g[g.outcomes == 2]),
            ("silent", g[g.cautions == ""]),
            ("unknown", g[g.cautions == "unavailable"]),
        ):
            hits = int(v.hit.sum())
            low, high = interval(hits, len(v))
            reports.append(
                {
                    "j": j,
                    "target": key,
                    "subset": label,
                    "n": len(v),
                    "hits": hits,
                    "coverage": v.hit.mean(),
                    "missing": (v.reason != "").sum(),
                    "lower": low,
                    "upper": high,
                    "below": v.below.sum(),
                    "above": v.above.sum(),
                    "mean_width": v.width.mean(),
                    "median_width": v.width.median(),
                    "widened": (v.cost.dropna() > 1 + 1e-9).mean(),
                    "median_ratio": v.cost.median(),
                    "p95": v.cost.quantile(0.95),
                }
            )
    v = pd.DataFrame(decisions)
    v.to_csv(o / "verdicts.csv", index=False)
    pd.DataFrame(reports).to_csv(o / "agreement.csv", index=False)
    print(v)
    source = Path(__file__)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    record = {
        "study": "x428",
        "commit": subprocess.check_output(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True
        ).strip(),
        "cells": list(cells),
        "replicates": SIZES,
        "stream": 42881923,
        "gate": {k: [line(j, k) for j in range(len(cells))] for k in ("par", "paf")},
        "mixed": "cells 4 and 10, 99% lower bound 0.92 on empty or agreeing",
        "empty": "cell 13 PAF, 99% lower bound 0.92 on fits without a focal responder, "
        "which must pass in cell 6 and fail in cell 13",
        "study_module_sha256": {"tests/studies/x428.py": digest(source)},
        "criteria_sha256": digest(source.with_suffix(".md")),
        "artifacts": {
            name: digest(o / name) for name in ("rows.parquet", "agreement.csv", "verdicts.csv")
        },
    }
    (o / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    assert v.clear.all()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        design()
        start = time.process_time()
        for j in range(len(cells)):
            for i in range(4):
                assert len(list(one(j, i, True))) == 2
        print("CPU", time.process_time() - start)
    elif mode == "run":
        run(Path(sys.argv[2]), int(sys.argv[3]))
    elif mode == "merge":
        merge(Path(sys.argv[2]))
    else:
        raise ValueError(mode)
