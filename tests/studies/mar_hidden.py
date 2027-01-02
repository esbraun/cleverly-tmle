"""Binary MAR coverage and width. See mar_hidden.md for the declaration."""

import hashlib
import json
import subprocess
import sys
import time
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError, DataError
from cleverly.inference import _hidden as H

# j=5..7 disable X426, 8 stacked, 9/10 smooth, 11 slope, 12 copied, 13 misspecified response.
cells = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (2, 1),
    (1, 0),
    (2, 0),
    (2, 1),
    (2, 0),
    (4, 0),
    (5, 0),
    (2, 0),
    (1, 1),
    (1, 0),
    (6, 0),  # small12
    (6, 0),  # small12 without the empty-cut noise for means and differences
]
R = 16000
keys = ["rr", "natural", "or", "ey0", "ey1", "ate"]


def design():
    k = [int(binom.ppf(0.995, R, p)) + 1 for p in (0.925, 0.92)]
    for a, p in zip(k, (0.925, 0.92), strict=True):
        assert binom.sf(a - 1, R, p) <= 0.005 < binom.sf(a - 2, R, p)
    a, b = binom.sf(np.array(k) - 1, R, [0.95, 0.94])
    c = binom.cdf(k[1] - 1, R, 0.84)
    bound = 1 - 6 * (1 - a) - 30 * (1 - b) - 6 * (1 - c)
    shipped = binom.sf(k[1] - 1, R, 0.952)
    control = binom.cdf(k[1] - 1, R, 0.88)
    bound -= (1 - shipped) + (1 - control)
    print(k, a, b, c, shipped, control, bound)
    assert bound >= 0.90
    return k


def integrate(bad, N):
    a, p = hermgauss(N)
    x, v, t = np.ix_(*([a * np.sqrt(2)] * 3))
    g = expit(-0.3 + (0.9 if bad else 0.4) * x - 0.3 * t)
    q = -3.2 + 0.6 * x + 0.4 * v
    b, u = expit(q), expit(q + 0.5)
    P = p[:, None, None] * p[None, :, None] * p[None, None, :] / np.pi**1.5
    return np.array([(P * h).sum() for h in (b, u, b * (1 - g) + u * g)])


truths = [integrate(k, 40) for k in (False, True)]
for k in (0, 1):
    np.testing.assert_allclose(truths[k], integrate(k, 60), rtol=0, atol=1e-11)


@contextmanager
def control(mode, missing):
    if mode == "off":
        with patch.object(H, "_mar_mode", return_value="off") as mock:
            yield
            assert mock.called == missing
        return
    if mode == "all":
        yield
        return
    bound, find = H._mar_bound, H._qualifying_cuts

    def checked(first, second, kind, *args, **kw):
        if mode == "floor" and kind == "rr":
            step, change = "_mar_floor", lambda k: True
        elif mode == "no_cross" and kind in ("level", "difference"):
            step, change = "_mar_nonratio_reach", lambda responder, *_: responder**2
        else:
            return bound(first, second, kind, *args, **kw)
        expected = 0

        def watch(*a, **kwargs):
            nonlocal expected
            found = find(*a, **kwargs)
            expected += len(range(0, len(found[1]), H._CUT_BLOCK))
            return found

        with (
            # Cell 15 removes all empty-cut noise, including the risk-only radius.
            patch.object(H, "_empty_radius", lambda d, *_: np.zeros_like(d))
            if mode == "no_cross"
            else nullcontext(),
            patch.object(H, "_qualifying_cuts", watch),
            patch.object(H, step, side_effect=change) as mock,
        ):
            result = bound(first, second, kind, *args, **kw)
            assert mock.call_count == expected, (step, kind, expected, mock.call_count)
            return result

    with patch.object(H, "_mar_bound", checked):
        yield


def refused(exc):
    # Native log contrasts and the derived ratio report domain errors as ValueError.
    return isinstance(exc, (CapabilityError, DataError)) or str(exc).startswith(
        (
            "the risk ratio needs both counterfactual means strictly positive",
            "the odds ratio needs both counterfactual means strictly inside",
            "the risk ratio needs both inputs strictly positive",
        )
    )


def interval(e):
    if isinstance(e, Exception):
        return np.nan, np.nan, np.nan, np.nan, f"{type(e).__name__}: {e}"
    if not e.supplies_inference:
        return e.psi, np.nan, np.nan, np.nan, str(e.inference)
    with np.errstate(over="ignore"):
        se, (lo, hi) = e.std_error, e.ci
    if not np.isfinite([e.psi, se, lo, hi]).all():
        return e.psi if np.isfinite(e.psi) else np.nan, np.nan, np.nan, np.nan, "nonfinite"
    assert se > 0 and lo <= hi
    return e.psi, se, lo, hi, ""


def one(j, i, smoke):
    law, cl = cells[j]
    rng = np.random.default_rng([42682137 if smoke else 42682139, j + 1, i, 38, 17])
    p, g = (0.5, 0.5) if law == 2 else (0.25, 0.4)
    Q = np.array(
        [[0.01, 0.30], [0.05, 0.01]]
        if law == 2
        else [[0.05, 0.22], [0.10, 0.10]]
        if law == 3
        else [[0.05, 0.05], [0.05, 0.22]]
    )

    def lr():
        return LogisticRegression(C=1e6, max_iter=500)

    def ix():
        return make_pipeline(PolynomialFeatures(2, interaction_only=True), lr())

    n = 500 if j == 12 else 2000
    cov = ["W"]
    if law == 6:
        p, g = 0.012, 0.5
        Q = np.array([[0.05, 0.05], [0.05, 0.9]])
    if law < 4 or law == 6:
        w = rng.binomial(1, p, n)
        a = rng.binomial(1, g, n)
        focal = (w == 1) & (a == int(law != 3))
        response = 0.02 if law == 6 else [0.65, 0.01, 0.002, 0.007][law]
        r = rng.binomial(1, np.where(focal, response, 0.9))
        y = rng.binomial(1, Q[a, w])
        d = pd.DataFrame({"W": w})
        b, u = Q @ [1 - p, p]
        o = (1 - g) * b + g * u
    else:
        ix = lr
        cov = ["W", "V", "T"]
        w, v, t = rng.normal(size=(3, n))
        bad = law == 5

        def prop(x, z):
            return expit(-0.3 + (0.9 if bad else 0.4) * x - 0.3 * z)

        def mean(x, y, a):
            return expit(-3.2 + 0.6 * x + 0.4 * y + 0.5 * a)

        a = rng.binomial(1, prop(w, t))
        r = rng.binomial(1, expit((0.9 + 0.8 * v if bad else 1.6 + 0.3 * v) - 0.3 * a))
        y = rng.binomial(1, mean(w, v, a))
        focal = np.ones(n, bool)
        d = pd.DataFrame({"W": w, "V": v, "T": t})
        b, u, o = truths[bad]
    d = d.assign(A=a, R=r, Y=np.where(r, y, np.nan))
    if j == 12:
        d = d.iloc[np.repeat(np.arange(n), 4)].reset_index(drop=True)
    d["Z"] = np.arange(2000) // 4
    truth = [u / b, b / o, u * (1 - b) / (b * (1 - u)), b, u, u - b]

    def fit(mode):
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            try:
                with control(mode, bool((r == 0).any())):
                    f = (
                        TMLE(
                            outcome_learner=ix(),
                            treatment_learner=lr(),
                            missingness_learner=lr() if j == 13 else ix(),
                            cross_fit=j == 8,
                            n_folds=5,
                            random_state=71,
                            simultaneous=False,
                            estimands=("ey0", "ey1", "ey_obs", "ate", "rr", "or"),
                        )
                        .fit(
                            d,
                            outcome="Y",
                            treatment="A",
                            delta="R",
                            covariates=cov,
                            **({"id": "Z"} if cl else {}),
                        )
                        .single()
                    )
                    try:
                        natural = f.ratio("ey0", "ey_obs", kind="rr")
                    except ValueError as exc:
                        if not refused(exc):
                            raise
                        natural = exc
                    es = [natural if k == "natural" else f[k] for k in keys]
            except ValueError as exc:
                if not refused(exc):
                    raise
                es = [exc] * len(keys)
            return es, "|".join(sorted({v.category.__name__ for v in ws}))

    ref, _ = fit("off")
    modes = {5: "off", 6: "off", 7: "off", 11: "floor", 15: "no_cross"}
    es, notes = fit(modes.get(j, "all"))
    out = []
    for k, (e, old) in enumerate(zip(es, ref, strict=True)):
        marks = {c.code for c in getattr(e, "cautions", ())}
        silent = not marks if hasattr(e, "cautions") else None
        psi, se, lo, hi, why = interval(e)
        base, _, l0, h0, why0 = interval(old)
        if np.isfinite([psi, base]).all():
            assert psi == base
        out.append(
            [
                j,
                i,
                k,
                psi,
                se,
                lo,
                hi,
                truth[k],
                r[focal].sum(),
                (r * y)[focal].sum(),
                str(getattr(e, "inference", "refused")),
                notes,
                "|".join(sorted(marks)),
                l0,
                h0,
                silent,
                why,
                why0,
            ]
        )
    return out


def declared(o):
    from tests.canonical.declared_run import outside, thread_refusals
    from tests.diagnostics.rm18_shared import refusals

    reasons = (
        refusals(False, ("tests/studies/mar_hidden.py", "tests/studies/mar_hidden.md"))
        + thread_refusals()
    )
    if reasons:
        raise SystemExit("\n".join(reasons))
    return outside(o, "declared")


def verdict(v, withheld):
    # Missing intervals cannot establish undercoverage.
    v = v.copy()
    controls = [5, 6, 7, 15]
    v.loc[controls] += withheld.loc[controls]
    a, b = design()
    assert (v.loc[0] >= a).all() and (v.loc[[1, 2, 3, 4, 8]] >= b).all().all()
    assert (v.loc[5, [0, 2, 4, 5]] < b).all() and (v.loc[[6, 7], 1] < b).all()

    assert v.loc[14, 5] >= b > v.loc[15, 5]


def merge(root):
    root = declared(root)
    files = sorted(root.glob("*/*.csv"))
    assert len(files) == len(cells) * R // 100
    columns = [
        "j",
        "i",
        "k",
        "psi",
        "se",
        "lo",
        "hi",
        "truth",
        "m",
        "y",
        "status",
        "notes",
        "marks",
        "l0",
        "h0",
        "silent",
        "reason",
        "reference_reason",
    ]

    def read(path):
        block = pd.read_csv(path, header=None)
        assert block.shape == (600, len(columns))
        block.columns = columns
        return block

    d = pd.concat(map(read, files), ignore_index=True)
    d = d.sort_values(["j", "i", "k"])
    assert np.array_equal(
        d[["j", "i", "k"]].values, np.indices((len(cells), R, 6)).reshape(3, -1).T
    )
    assert np.isfinite(d[["truth", "m", "y"]]).all().all()
    d["withheld"] = d.reason.notna()
    d["reference_withheld"] = d.reference_reason.notna()
    for absent, fields in [
        (d.withheld, ["se", "lo", "hi"]),
        (d.reference_withheld, ["l0", "h0"]),
    ]:
        assert d.loc[absent, fields].isna().all().all()
        given = d.loc[~absent, fields]
        assert np.isfinite(given).all().all() and (given.iloc[:, -2] <= given.iloc[:, -1]).all()
    assert np.isfinite(d.loc[~d.withheld, "psi"]).all() and (d.loc[~d.withheld, "se"] > 0).all()
    d["hit"] = d.truth.between(d.lo, d.hi)
    d["basehit"] = d.truth.between(d.l0, d.h0)
    for name, l, h in [("width", d.lo, d.hi), ("base", d.l0, d.h0)]:
        d[name] = h - l
        ix = d.k < 3
        d.loc[ix, name] = np.log(h[ix]) - np.log(l[ix])
    d["relative"] = d.width / d.base
    d["seen"] = np.select([d.m == 0, d.y == 0, d.y == d.m], ["empty", "zeros", "ones"], "mixed")
    d["error"] = d.psi - d.truth
    d["working"] = d.psi
    d.loc[d.k < 3, "working"] = np.log(d.loc[d.k < 3, "psi"])
    d["below"] = d.hi < d.truth
    d["above"] = d.lo > d.truth
    for filename, groups in [("width", []), ("response", ["seen"]), ("cautions", ["silent"])]:
        tab = d.groupby(["j", "k", *groups], dropna=False).agg(
            count=("hit", "size"),
            coverage=("hit", "mean"),
            withheld=("withheld", "sum"),
            reference_withheld=("reference_withheld", "sum"),
            below=("below", "mean"),
            above=("above", "mean"),
            old=("basehit", "mean"),
            width=("width", "mean"),
            median=("width", "median"),
            old_median=("base", "median"),
            relative=("relative", "median"),
            bias=("error", "mean"),
            std_error=("se", "mean"),
            sd=("working", "std"),
        )
        tab["ratio"] = tab.std_error / tab.sd
        tab.to_csv(root / f"{filename}.csv")
    d.groupby(
        ["j", "k", "status", "notes", "marks", "reason", "reference_reason"], dropna=False
    ).size().to_csv(root / "status.csv")
    d.to_parquet(root / "rows.parquet", index=False)
    v = d.groupby(["j", "k"]).hit.sum().unstack()
    v.to_csv(root / "hits.csv")
    print(v)
    source = Path(__file__)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    record = {
        "study": "mar_hidden",
        "commit": subprocess.check_output(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True
        ).strip(),
        "stream": 42682139,
        "replicates": R,
        "cells": cells,
        "keys": keys,
        "gate": [int(i) for i in design()],
        "study_module_sha256": {"tests/studies/mar_hidden.py": digest(source)},
        "criteria_sha256": digest(source.with_suffix(".md")),
        "artifacts": {
            n: digest(root / n)
            for n in (
                "width.csv",
                "response.csv",
                "cautions.csv",
                "status.csv",
                "rows.parquet",
                "hits.csv",
            )
        },
    }
    (root / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    verdict(v, d.groupby(["j", "k"]).withheld.sum().unstack())


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    design()
    if mode == "smoke":
        t = time.process_time()
        for j in range(len(cells)):
            for i in range(6):
                assert len(one(j, i, True)) == 6
        sec = time.process_time() - t
        print(sec, sec * R / 6 / 3600)
    elif mode == "merge":
        merge(Path(args[0]))
    elif mode == "run":
        o, s = declared(Path(args[0])), int(args[1])
        assert 1 <= s <= 8 and hasattr(H, "_mar_bound")
        for j in range(len(cells)):
            for b in range(s - 1, R // 100, 8):
                f = o / f"{j}-{b}.csv"
                if f.exists():
                    continue
                tmp = f.with_suffix(".tmp")
                pd.DataFrame(
                    [z for i in range(100 * b, 100 * b + 100) for z in one(j, i, False)]
                ).to_csv(tmp, index=False, header=False)
                tmp.replace(f)
                print(j, b, flush=True)
    else:
        raise ValueError(mode)
