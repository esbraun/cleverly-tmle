"""Coverage of tilted PAR and PAF. See x399.md."""

import hashlib
import json
import subprocess
import sys
import time
import warnings
from contextlib import ExitStack
from dataclasses import replace
from math import fsum, ulp
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier

from cleverly.estimators import TMLE
from cleverly.inference import results
from cleverly.inference.delta import reference_quantile
from cleverly.inference.influence import apply_leverage
from cleverly.sensitivity.missingness import missingness_tilt
from cleverly.utils.quantiles import beta_quantile

cells = (
    "ordinary",
    "few",
    "ref_p2",
    "slope",
    "rev3",
    "multi_tree",
    "multi_logit",
    "extrap",
    "extrap_slope",
)
R = (4000, 12000, 12000, 4000, 4000, 4000, 4000, 12000, 4000)


def line(n):
    return binom.isf(0.005, n, 0.92).astype(int) + 1


def design():
    for n in (800, 4000, 12000):
        k = int(line(n))
        assert beta_quantile(0.005, k, n - k + 1) >= 0.92 > beta_quantile(0.005, k - 1, n - k + 2)
        print(n, k, binom.sf(k - 1, n, 0.95))

    def random_gate(N, h, p, control=False, multi=False):
        n = np.arange(1, N + 1)
        k = np.ceil(0.9 * n) if multi else line(n)
        prob = binom.cdf(k - 1, n, p) if control else binom.sf(k - 1, n, p)
        return np.sum(binom.pmf(n, N, h) * prob)

    good = random_gate(12000, 0.15, 0.95)
    stress = random_gate(4000, 0.08, 0.95, multi=True)
    controls = [binom.cdf(line(4000) - 1, 4000, p) for p in (0.91, 0.90, 0.65)]
    sub = [random_gate(4000, 0.15, p, True) for p in (0.65, 0.46, 0.05)]
    loss = sum(2 * binom.cdf(line(n) - 1, n, 0.95) for n in (*R[:3], R[7]))
    family = 1 - loss - 6 * (1 - good) - 2 * (1 - stress) - sum(1 - x for x in controls + sub)
    print(good, stress, controls, sub, family)
    assert family >= 0.90


def legacy(a, n, alpha, B, O, paf):
    """Independently compute both BASE bounds before node subtraction."""
    b, c = (-1 / O, B / O**2) if paf else (-1.0, 1.0)
    p = a.population
    node = p.nodes[0]
    w = p.weights
    total = w.sum()
    z = reference_quantile(alpha)
    out = np.zeros(3)
    for j, G in enumerate(n.chances[0].T):
        k = n.kappa[:, j]
        pi = n.response[:, j]
        u = b * a.chances[0][:, j]
        H = w * abs(u + c * G)
        L = w * k * u / node.bounded[:, j]
        U = w * k * c / pi
        f = (node.taken == j) & np.isfinite(p.outcome)
        credit = (((L * a.residuals[0] + U * n.residuals[0])[f] / total) ** 2).sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = H * k / np.where(G > 0, node.raw[:, j], 1.0)
        S = E = R3 = 0.0
        pred = a.predictions[0][:, j]
        for order, v in ((abs(L + U), None), (raw, None), (-pred, 0), (pred, 1)):
            idx = np.argsort(-order, kind="stable")
            idx = idx[H[idx] > 0]
            m = 0
            seen = v
            slope = obs = mis = 0.0
            cb = co = lb = lo = rb = ro = 0.0
            t = n.tilt[j]
            F = pi * pred + (1 - pi) * expit(logit(pred) + t)
            for l, i in enumerate(idx):
                if f[i]:
                    y = p.outcome[i]
                    if seen is not None and seen != y:
                        break
                    seen = y
                    m += 1
                slope += H[i] * k[i]
                obs += H[i] * pi[i]
                mis += H[i] * (1 - pi[i])
                if paf:
                    wb = w[i] * a.chances[0][i, j] / total
                    wo = w[i] * G[i] / total
                    cb += wb * F[i]
                    co += wo * F[i]
                    lb += wb * pi[i]
                    lo += wo * pi[i]
                    rb += wb * (1 - pi[i])
                    ro += wo * (1 - pi[i])
                if l + 1 < len(idx):
                    x, y = order[idx[l : l + 2]]
                    if x == y or (np.isfinite(x) and abs(x - y) <= 1e-9 * max(abs(x), abs(y))):
                        continue
                q = -np.expm1(np.log(alpha / 2) / m) if m else 1.0
                h = expit(logit(q) + (-1 if seen == 1 else 1) * n.tilt[j])
                S = max(S, q * slope)
                E = max(E, q * obs + h * mis)
                if paf:
                    for T in [0.0, 1.0] if not m else [q if seen == 0 else 1 - q]:
                        ht = expit(logit(T) + t)
                        ao = T * lo + ht * ro
                        den = fsum((O, -co, ao))
                        if den <= 8 * ulp(max(O, co, ao)):
                            continue
                        num = np.clip(fsum((B, -cb, T * lb + ht * rb)), 0.0, 1.0)
                        R3 = max(R3, total * abs(B / O - num / den))
        out += np.maximum(0, (np.array([S, max(S, E), max(S, E, R3)]) / total / z) ** 2 - credit)
    return out


def lr():
    return LogisticRegression(C=1e6, max_iter=500)


def ix():
    return make_pipeline(PolynomialFeatures(2, interaction_only=True), lr())


def legacy_hide(variance, added, endpoint):
    """Historical shown subset after leverage and node subtraction."""
    return np.sqrt(variance + endpoint) > 1.1 * np.sqrt(variance + added)


def draw(j, i, smoke):
    seed = np.random.SeedSequence([39986271, 2 if smoke else 1, j + 1, i + 1, 39])
    rng = np.random.default_rng(seed)
    multi = j in (5, 6)
    extra = j >= 7
    g = 0.5 if extra else 0.4
    ref = j in (2, 4)
    pw = np.array([0.5, 0.25, 0.25] if multi else [0.5, 0.5] if extra else [0.75, 0.25])
    w = rng.choice(len(pw), 2000, p=pw)
    a = rng.binomial(1, g, len(w))
    Q = np.full((2, len(pw)), 0.05)
    pi = np.full_like(Q, 0.9)
    if ref:
        Q[1] = 0.10
    Q[int(not ref), 1:] = 0.22
    pi[int(not ref), 1:] = 0.007 if ref else (0.65 if j == 0 else 0.01)
    if extra:
        Q[:] = [[0.01, 0.30], [0.05, 0.01]]
        pi[1, 1] = 0.002
    d = rng.binomial(1, pi[a, w])
    y = rng.binomial(1, Q[a, w])
    frame = pd.DataFrame({"A": a, "W": (w == 1) * 1, "R": d, "Y": np.where(d, y, np.nan)})
    if multi:
        frame["V"] = (w == 2) * 1
    B, T = (pi * Q + (1 - pi) * expit(logit(Q) + 2)) @ pw
    O = (1 - g) * B + g * T
    state = int(seed.generate_state(1)[0])
    old = {}
    attr = results.attributable

    def capture(e, arm, natural, b, o, **kw):
        x = attr(e, arm, natural, b, o, **kw)
        s, v, r3 = legacy(arm, natural, e.alpha, b, o, e.scale == "fraction")

        def alt(bound):
            u = replace(x, _contrast=replace(x._contrast, bound=bound))
            lev = f[e.name].leverage
            return apply_leverage(u, lev) if lev is not None else u

        l, h = alt(s), alt(v)
        hide = legacy_hide(l.variance, l._added, v)
        control = alt(r3)
        old[e.name] = (l, h, control, hide)
        return x

    with warnings.catch_warnings(record=True) as ws, ExitStack() as ctx:
        warnings.simplefilter("always")
        f = (
            TMLE(
                outcome_learner=DecisionTreeClassifier(max_depth=3, random_state=state)
                if j == 5
                else ix(),
                treatment_learner=lr(),
                missingness_learner=ix(),
                cross_fit=multi,
                n_folds=5,
                simultaneous=False,
                random_state=state,
                estimands=("par", "paf"),
            )
            .fit(
                frame,
                delta="R",
                outcome="Y",
                treatment="A",
                covariates=["W", "V"] if multi else ["W"],
            )
            .single()
        )
        ctx.enter_context(patch.object(results, "attributable", capture))
        tab = missingness_tilt(f, [2.0]).to_frame()
    mask = (w > 0) & (a != int(ref)) & (d == 1)
    qhat = f.repeats[0].nuisance.outcome.arms
    err = np.sqrt(np.mean([(qhat[h] - Q[h, w]) ** 2 for h in (0, 1)]))
    rows = []
    for x in tab.itertuples():
        name = x.estimand
        l, h, control, hide = old[name]
        assert x.interval_status in ("targeted", "targeted_descriptive")
        assert x.psi == l.psi == h.psi and x.std_err + 1e-10 >= h.std_error
        assert np.isfinite([x.ci_lower, x.ci_upper, x.std_err]).all()
        lo, hi = l.ci if j in (3, 8) else control.ci if j == 4 else (x.ci_lower, x.ci_upper)
        truth = O - B if name == "par" else 1 - B / O
        rows.append(
            {
                "j": j,
                "i": i,
                "target": name,
                "m": mask.sum(),
                "ev": y[mask].sum(),
                "hide": int(hide),
                "psi": x.psi,
                "truth": truth,
                "lo": lo,
                "hi": hi,
                "se": l.std_error if j in (3, 8) else control.std_error if j == 4 else x.std_err,
                "slope_lo": l.ci[0],
                "slope_hi": l.ci[1],
                "status": x.interval_status,
                "qrmse": err,
                "notes": "|".join(sorted({z.category.__name__ for z in ws})),
            }
        )
    return rows


def declared(o):
    from tests.canonical.declared_run import outside, thread_refusals
    from tests.diagnostics.rm18_shared import refusals

    reasons = (
        refusals(False, ("tests/studies/x399.py", "tests/studies/x399.md")) + thread_refusals()
    )
    if reasons:
        raise SystemExit("\n".join(reasons))
    return outside(o, "declared")


def run(o, s):
    o = declared(o)
    assert 1 <= s <= 8
    for j, N in enumerate(R):
        for b in range(s - 1, N // 100, 8):
            f = o / f"{j}-{b}.csv"
            if f.exists():
                continue
            rows = [r for i in range(100 * b, 100 * b + 100) for r in draw(j, i, False)]
            tmp = f.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(f)
            print(j, b, flush=True)


def merge(o):
    o = declared(o)
    files = sorted(o.glob("*/*.csv"))
    assert len(files) == sum(R) // 100
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return score(d, o)


def score(d, o):
    """Save every cell, including failed controls, before deciding the family."""
    keys = ["j", "i", "target"]
    d = d.sort_values(keys)
    assert list(map(tuple, d[keys].values)) == [
        (j, i, t) for j, N in enumerate(R) for i in range(N) for t in ("paf", "par")
    ]
    assert np.isfinite(d.drop(columns=["notes", "status", "target"])).all().all()
    assert ((d.se > 0) & (d.lo <= d.hi) & d.hide.isin([0, 1])).all()
    d["below"] = d.hi < d.truth
    d["above"] = d.lo > d.truth
    d["hit"] = ~(d.below | d.above)
    d["width"] = d.hi - d.lo
    d["seen"] = np.select([d.m == 0, d.ev == 0, d.m == d.ev], ["empty", "zeros", "ones"], "mixed")
    d.to_parquet(o / "rows.parquet", index=False)
    d.groupby([*keys[::2], "hide", "seen"]).agg(
        {
            "width": ["mean", "median"],
            "hit": ["size", "mean"],
            "below": "sum",
            "above": "sum",
            "qrmse": "mean",
        }
    ).to_csv(o / "agreement.csv")
    d.groupby(["j", "target", "seen"]).agg(
        {"width": ["mean", "median"], "hit": ["size", "mean"]}
    ).to_csv(o / "states.csv")
    checks = []
    for (j, t), x in d.groupby(["j", "target"]):
        for label, z in [("all", x), ("shown", x[x.hide == 0]), ("restored", x[x.hide == 1])]:
            n = len(z)
            k = int(z.hit.sum())
            low = beta_quantile(0.005, k, n - k + 1) if k else 0.0
            high = beta_quantile(0.995, k + 1, n - k) if k < n else 1.0
            gate = "report"
            if label == "all" or (label == "restored" and j != 0):
                if j <= 2 or j == 7:
                    gate = "pass"
                if (j, t) in ((3, "par"), (4, "paf"), (8, "paf")):
                    gate = "fail"
                if j == 6 and label == "restored":
                    gate = "review"
            ok = gate == "report" or (
                n > 0 and (k / n >= 0.90 if gate == "review" else (low >= 0.92) == (gate == "pass"))
            )
            checks.append(
                [cells[j], t, label, k, n, low, high, z.width.mean(), z.width.median(), gate, ok]
            )
    table = pd.DataFrame(
        checks,
        columns=[
            "cell",
            "target",
            "part",
            "hits",
            "n",
            "lower",
            "upper",
            "mean",
            "median",
            "gate",
            "clear",
        ],
    )
    table.to_csv(o / "verdicts.csv", index=False)
    print(table.to_string(index=False))
    source = Path(__file__).resolve()

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    record = {
        "study": "x399",
        "commit": subprocess.check_output(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True
        ).strip(),
        "cells": list(cells),
        "replicates": R,
        "stream": 39986271,
        "study_module_sha256": {"tests/studies/x399.py": digest(source)},
        "criteria_sha256": digest(source.with_suffix(".md")),
        "artifacts": {
            name: digest(o / name)
            for name in ("rows.parquet", "agreement.csv", "states.csv", "verdicts.csv")
        },
    }
    (o / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    assert table.clear.all()


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    design()
    if mode == "smoke":
        times = []
        for j, name in enumerate(cells):
            start = time.process_time()
            for i in range(10):
                assert len(draw(j, i, True)) == 2
            times.append(time.process_time() - start)
            print(name, times[-1], flush=True)
        print(np.dot(times, R) / 36000)
    elif mode == "run":
        run(Path(args[0]), int(args[1]))
    elif mode == "merge":
        merge(Path(args[0]))
    elif mode != "design":
        raise ValueError(mode)
