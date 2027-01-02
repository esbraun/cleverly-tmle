"""Conditional coverage of rule means. Run from the declared worktree only."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.stats import binom, norm
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators.tmle import TMLE
from cleverly.inference._hidden import _full_levels
from cleverly.interventions import Rule, Static
from cleverly.longitudinal import LTMLE, DynamicRegimen

TIMING = 38762012
REGISTERED = 38762013


def data(g, n=1000, q=0.02, p=0.005, o=0.4):
    w = g.uniform(size=n)
    a = g.binomial(1, 0.4, n)
    y = g.binomial(1, np.where((a == 1) & (w > 1 - q), p, o))
    return pd.DataFrame({"W": w, "A": a, "Y": y})


def fit(f, q=0.02, k=1, learner=None, **kw):
    rule = DynamicRegimen("rule", (lambda h: (h["W"] > 1 - q).astype(float),), rule_kind="known")
    return LTMLE(
        {"never": 0, "rule": rule},
        reference="never",
        outcome_learner=LinearRegression() if learner is None else learner,
        treatment_learner=LogisticRegression(),
        n_folds=k,
        random_state=387170011,
    ).fit(f, outcome="Y", treatment=["A"], baseline=["W"], time_varying=[[]], **kw)


def flat(f, q):
    y = f.Y[(1 - q < f.W) & (f.A == 1)]
    return len(y) > 0 and y.min() == y.max()


def point(f):
    return TMLE(
        interventions=[
            Rule(lambda d: (d["W"] > 0.98).astype(int), name="rule", rule_kind="known"),
            Static(0),
        ],
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        cross_fit=False,
        random_state=387170011,
    ).fit(f, outcome="Y", treatment="A", covariates=["W"])


def hard(u, x, b):
    L = np.repeat([0, 1], [2800, 28])
    a = (np.arange(len(L)) % 7 == 6).astype(int)
    w = ((np.arange(len(L)) // 7) % 100 == 1).astype(int)
    f = pd.DataFrame(
        {
            "W": np.tile(w, 2),
            "L2": np.tile(L, 2),
            "B": np.repeat([1, 0], len(L)),
            "A": np.tile(a, 2),
        }
    )
    f["C1"] = f["C2"] = 1
    f.loc[len(f) - 1, "C2"] = 0
    y = np.zeros(len(f))
    for j, k in enumerate((x, b)):
        y[np.flatnonzero((L + a == 0) & (w == j))[:k]] = 1
    y[np.flatnonzero(L * a)] = u
    y[-1] = np.nan
    f["Y"] = y
    rule = DynamicRegimen("mix", (1, lambda h: h["L2"]), rule_kind="known")
    r = LTMLE(
        {"mix": rule},
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        censoring_learner=LogisticRegression(),
        n_folds=1,
        random_state=387170011,
    ).fit(
        f,
        outcome="Y",
        treatment=["B", "A"],
        censoring=["C1", "C2"],
        baseline=["W"],
        time_varying=[[], ["L2"]],
    )
    return next(iter(r.estimates.values()))


def worst(c, alpha):
    x = np.sort(np.abs(c))[::-1]
    assert len(x) and np.isfinite(x).all() and x[-1] > 0
    y = np.log(x)
    t = (np.cumsum(y) + np.log(alpha) - np.log(2)) / np.arange(1, len(x) + 1)
    k = np.flatnonzero(t <= y)[-1]
    return float(x @ (-np.expm1(np.minimum(0, t[k] - y))))


def trial(e, prefix=1.0):
    a = e._before_level
    assert a is not None and a.supplies_inference
    if e.supplies_inference:
        # A point fit corrects its sampling variance for the rows in each arm.
        a = replace(a, variance=e.variance, leverage=e.leverage)

    r = a._record
    w = r.population.weights
    (msk,) = _full_levels(r, r, a.alpha, (1.0, 0.0), (1, 1))
    m = msk[0]
    (lev,) = np.unique(r.population.nodes[-1].taken[m])
    p = np.average(prefix * r._policy(len(r.population.nodes) - 1)[:, lev], weights=w)
    b = worst(r.final_score[m] / w.sum(), a.alpha)
    d = max(b, -p * np.expm1(np.log(a.alpha / 2) / m.sum()))

    def add(x):
        return replace(a, variance=(np.sqrt(a.variance) + x / norm.isf(a.alpha / 2)) ** 2)

    return a, add(b), add(d), int(m.sum()), p, b, d


def two(g, censor=False):
    n = 1000
    w = g.uniform(size=n)
    a = g.binomial(1, 0.5, n)
    l = g.binomial(1, 0.5, n)
    b = g.binomial(1, np.where(w > 0.85, 0.03, 0.4))
    y = g.binomial(1, np.where((w > 0.85) & (b == 1), 0.5, 0.4))
    f = pd.DataFrame({"W": w, "A": a, "L": l, "B": b, "Y": y})
    kw = {}
    if censor:
        f["C1"] = g.binomial(1, 0.7, n)
        f["C2"] = 1.0
        f.loc[f.C1 == 0, ["L", "B", "Y", "C2"]] = np.nan
        kw = {"censoring_learner": LogisticRegression()}
    z = f.Y[(f.W > 0.85) & (f.A == 1) & (f.B == 1)]
    if not len(z) or z.min() != z.max():
        return
    plan = DynamicRegimen("rule", (1, lambda h: (h["W"] > 0.85).astype(float)), rule_kind="known")
    result = LTMLE(
        {"rule": plan},
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=1,
        random_state=387170011,
        **kw,
    ).fit(
        f,
        outcome="Y",
        treatment=["A", "B"],
        baseline=["W"],
        censoring=["C1", "C2"] if censor else None,
        time_varying=[[], ["L"]],
    )
    steps = {s.time: s for s in next(iter(result.fits.values())).steps}
    prefix = np.where(steps[2].at_risk, steps[1].clever, 0.0)
    assert np.all(prefix[f.B.isna()] == 0)
    return next(iter(result.estimates.values())), prefix


N = [32, 2000, 2000, 4000, 2000, 2000, 2000, 1000, 1000]
# Cell 1 samples without a finite targeting solution: the rate, and the most that may occur.
SEPARATED, MOST = 0.00071, 6


def draw(j, i, root):
    g = np.random.default_rng([root, j, i, 1, 9])
    if j in (4, 7):
        while (row := two(g)) is None:
            pass
        return *row, 0.415, False
    if j in (6, 8):
        e = hard(g.integers(2), g.binomial(2376, 0.0175), g.binomial(24, 0.0175))
        r = e._before_level._record
        n = r.population.nodes[0]
        # First retention is one and the rule starts at one.
        return e, (n.taken == 1) / n.bounded[:, 1], 54 / 2424, False
    q = 0.5 if j in (0, 3) else 0.02
    kw = {}
    while True:
        f = data(g, 400, q, 0.4 if j == 0 else 0.03, 0.2) if j in (0, 3) else data(g)
        t = {0: 0.3, 3: 0.115}.get(j, 0.3921)
        if j == 5:
            f["H"] = 1.0
            f.loc[:5, ["W", "A", "H"]] = [0.999, 1, 30.0]
            f.loc[:5, "Y"] = g.integers(2)
            kw = {"weights": "H"}
            t = (994 * t + 90) / 1174
        if j == 0:
            if all(f.Y[(a == f.A) & ((f.W > 0.5) == a)].nunique() == 2 for a in (0, 1)):
                break
        elif flat(f, q):
            break
    if j == 1 or (j == 0 and i % 2):
        if j == 0:
            f.W = 0.98 + (f.W - 0.5) * 0.03
        result = point(f).single()
        e = result.estimates["ey_regime[rule]"]
        separated = result.fluctuations["regime"].separation is not None
    else:
        e = fit(f, q, 5 if j == 2 else 1, **kw).estimates["ey_regimen[rule]"]
        separated = False
    return e, 1.0, t, separated


def one(j, i, root):
    e, r, t, separated = draw(j, i, root)
    if not j:
        assert not e._level_hits and e.supplies_inference
        return [
            j,
            i,
            e.inference,
            e.support.label,
            np.r_[e.psi, e.variance, e.std_error, e.ci, e.pvalue, e.influence_curve]
            .astype("<f8")
            .tobytes()
            .hex(),
        ]
    if (
        j == 1
        and separated
        and e.inference == "constant_arm_cell_plugin"
        and not e._level_hits
        and e._before_level is None
    ):
        # A withheld interval is a miss at the full length, and adds no ordinary length.
        return [j, i, 0, 1.0, 0, 0.0, 0, 1.0, 0, 0.0, 0.0, 0.0, t, e.psi, 0.0, 0.0]
    assert len(e._level_hits) == 1
    a, omit, new, m, p, b, d = trial(e, r)
    if root != TIMING:
        assert e.supplies_inference
        np.testing.assert_allclose(
            [e.psi, e.std_error, *e.ci], [a.psi, new.std_error, *new.ci], rtol=1e-10, atol=1e-13
        )
        new = e

    def read(x):
        l, h = x.ci
        assert 0 <= l <= h <= 1 and np.isfinite(x.std_error)
        return [int(l <= t <= h), h - l]

    assert new.ci[0] <= a.ci[0] <= a.ci[1] <= new.ci[1]
    return [
        j,
        i,
        *read(new),
        *read(a),
        *read(omit),
        m,
        p,
        b,
        d,
        t,
        a.psi,
        a.std_error,
        new.std_error,
    ]


def size():
    fail = 0.0
    for j, n in enumerate(N[1:7], 1):
        k = int(binom.isf(0.005, n, 0.92)) + 1
        loss = binom.cdf(k - 1, n, 0.95 * (1 - SEPARATED * (j == 1)))
        if j == 1:
            loss += binom.sf(MOST, n, SEPARATED)
        if j == 3:
            loss += np.exp(-2 * n * 0.06**2 / 2.5**2)
        print(j, k, 1 - loss)
        fail += loss
    miss = binom.cdf(7, N[7], 0.04)
    hi = int(binom.ppf(0.005, N[8], 0.92)) - 1
    red = binom.sf(hi, N[8], 0.63)
    print("controls", 1 - miss, hi, 1 - red, "joint", 1 - fail - miss - red)
    assert 1 - fail - miss - red >= 0.90


def passes(j, x):
    """Apply declared paired and exact binomial criteria to one complete cell."""
    n = N[j]
    assert len(x) == n and np.isfinite(x).all()
    k = x[:, 2].sum()
    if j == 7:
        w = x[:, 2] - x[:, 6]
        ok = (w >= 0).all() and w.sum() >= 8
    elif j == 8:
        ok = binom.cdf(x[:, 4].sum(), n, 0.92) < 0.005
    else:
        ok = binom.sf(k - 1, n, 0.92) < 0.005
    if j == 1:
        ok = ok and (x[:, 8] == 0).sum() <= MOST
    if j == 3:
        ok = ok and x[:, 3].mean() <= 2.5 * x[:, 5].mean()
    return bool(ok)


def merge(o):
    bad = []
    for j, n in enumerate(N):
        a = [json.loads((o / f"{j}-{i}.json").read_text()) for i in range(n)]
        assert [x[:2] for x in a] == [[j, i] for i in range(n)]
        if j == 0:
            assert a == json.loads((o / "parent.json").read_text())
            continue
        x = np.array(a)
        ok = passes(j, x)
        print(j, x[:, 2:8].mean(0), "withheld", int((x[:, 8] == 0).sum()), ok)
        if not ok:
            bad.append(j)
    if bad:
        raise SystemExit(f"RED {bad}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without optimization")
    mode = sys.argv[1]
    if mode == "size":
        size()
    elif mode == "time":
        for j in range(len(N)):
            start = process_time()
            rows = [one(j, i, TIMING) for i in range(12)]
            print(j, (process_time() - start) / 12, flush=True)
    elif mode == "parent":
        print(json.dumps([one(0, i, REGISTERED) for i in range(N[0])]))
    elif mode == "merge":
        merge(Path(sys.argv[2]))
    elif mode == "run":
        o = Path(sys.argv[2])
        s = int(sys.argv[3])
        assert 1 <= s <= 8
        for j, n in enumerate(N):
            for i in range(s - 1, n, 8):
                dest = o / f"{j}-{i}.json"
                if not dest.exists():
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_text(json.dumps(one(j, i, REGISTERED)) + "\n")
                    tmp.replace(dest)
