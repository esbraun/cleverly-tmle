"""Gated design for ratios of overlapping policies. Run only the separate smoke stream locally."""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly import CausalStudy, RegimeMean, TimeToEvent
from cleverly.data.mediation_data import MediationData
from cleverly.estimators import TMLE
from cleverly.estimators.mediation import MediationTMLE
from cleverly.inference._hidden import _cuts, _groups, _reach, _shared_views
from cleverly.inference.delta import reference_quantile
from cleverly.inference.influence import median_estimates
from cleverly.interventions import Incremental, Rule, Static, Stochastic
from cleverly.longitudinal import LTMLE, DynamicRegimen, Separable
from cleverly.sensitivity.missingness import _targeted_tilt, _tilt_targets, missingness_tilt
from cleverly.utils.quantiles import beta_quantile

REPLICATES = 4000
SEED = 935201
SMOKE_SEED = 935202


def _lr():
    return LogisticRegression(C=1e6, max_iter=500)


def _ix():
    return make_pipeline(PolynomialFeatures(2, interaction_only=True), _lr())


def _px():
    return make_pipeline(PolynomialFeatures(2, interaction_only=True), LinearRegression())


def _policy_rule(frame):
    return (np.asarray(frame["S"]) == 0).astype(float)


def _low(frame):
    return (np.asarray(frame["X"]) < 0.4).astype(float)


def _high(frame):
    return (np.asarray(frame["X"]) > 0.98).astype(float)


POINT = {
    "skewed": (4000, 0.05, 0.1, (0.2, 0.2), (0.05, 0.2)),
    "skewed_or": (4000, 0.05, 0.1, (0.2, 0.2), (0.05, 0.2)),
    "hidden_side": (4000, 0.05, 0.1, (0.2, 0.2), (0.1, 0.1)),
    "empty_side": (4000, 0.01, 0.1, (0.2, 0.2), (0.1, 0.4)),
    "shared_rare": (3000, 0.106, 0.1, (0.0254, 0.0072), (0.0527, 0.8737)),
    "two_parts": (6000, 0.03, 0.1, (0.2, 0.2), None),
    "natural": (3000, 0.3, 0.9, (0.0124, 0.0172), (0.0106, 0.2774)),
    "tilt": (4000, 0.0, 0.5, (0.0045, 0.045), (0.0045, 0.045)),
    "large": (4000, 0.3, 0.5, (0.2, 0.2), (0.1, 0.2)),
    "two_ways": (2000, 0.4, 0.5, (0.1, 0.13), (0.1, 0.13)),
}
NODES = {
    "part_first": (
        "end",
        6000,
        0.1,
        (0.5, 0.05),
        0.5,
        ((0, 0), (0, 0)),
        ((0.01, 0.01), (0.7, 0.15)),
    ),
    "early_event": (
        "event",
        6000,
        0.1,
        (0.5, 0.05),
        0.5,
        ((0.007, 0.007), (0.4, 0.07)),
        ((0.003, 0.003), (0.5, 0.08)),
    ),
    "shared_event": (
        "event",
        4000,
        0.106,
        (0.1, 0.1),
        0.5,
        ((0.0036, 0.0036), (0.0267, 0.6)),
        ((0.0036, 0.0036), (0.0267, 0.68)),
    ),
    "regimens": ("second", 4000, 0.1, (0.5, 0.5), 0.3, None, ((0.2, 0.2), (0.1, 0.03))),
    "empty_shared": (
        "empty",
        3500,
        (0.02, 0.78),
        (0.5, 0.04, 0.5),
        None,
        None,
        ((0.02, 0.02), (0.02, 0.8), (0.03, 0.08)),
    ),
}


def _point(c, rng):
    n, pw, g, qo, qs = POINT[c]
    S = rng.binomial(1, pw, n)
    A = rng.binomial(1, g, n)
    qs = qs or (0, 0)
    q = np.where(S == 1, np.where(A == 1, qs[1], qs[0]), np.where(A == 1, qo[1], qo[0]))
    if (
        c == "two_parts"
    ):  # a part of 1% with chance .5 and risk .3, and a part of 2% with chance .05 and risks .2 untreated and .1 treated
        S2 = S * rng.binomial(1, 2 / 3, n)
        A = np.where(S == 0, A, rng.binomial(1, np.where(S2 == 1, 0.05, 0.5)))
        q = np.where(S == 0, 0.2, np.where(S2 == 0, 0.3, np.where(A == 1, 0.1, 0.2)))
    else:
        S2 = 0 * S
    X = rng.uniform(size=n)
    Y = rng.binomial(1, q)
    f = pd.DataFrame({"Y": Y, "A": A, "S": S, "S2": S2, "X": X})
    kw = {
        "treatment_learner": _lr(),
        "cross_fit": False,
        "simultaneous": False,
        "estimands": None,
        "random_state": 0,
    }
    kind = "or" if c.endswith("_or") else "rr"

    def pop(po, ps):
        return (1 - pw) * (po * qo[1] + (1 - po) * qo[0]) + pw * (ps * qs[1] + (1 - ps) * qs[0])

    if c == "tilt":
        f["g1"] = 0.5
        f["g0"] = 0.5
        r = (
            TMLE(outcome_learner=_lr(), **kw, incremental=[Incremental(1.0), Incremental(2.0)])
            .fit(
                f,
                outcome="Y",
                treatment="A",
                covariates=["X"],
                treatment_probabilities={0: "g0", 1: "g1"},
            )
            .single()
        )
        nm = ("ey_ipsi[odds x2]", "ey_ipsi[natural course]")
        t = (pop(2 / 3, 2 / 3), pop(0.5, 0.5))
    elif c == "two_ways":
        r = (
            TMLE(
                outcome_learner=_lr(),
                **kw,
                interventions=[
                    Rule(_low, name="one", rule_kind="known"),
                    Rule(_high, name="two", rule_kind="known"),
                ],
            )
            .fit(f, outcome="Y", treatment="A", covariates=["X"])
            .single()
        )
        nm = ("ey_regime[one]", "ey_regime[two]")
        t = (pop(0.4, 0.4), pop(0.02, 0.02))
    elif c == "natural":
        # "treat all except in S" against the natural course
        def chance(W):
            return np.tile([1 - g, g], (len(W), 1))

        r = (
            TMLE(
                outcome_learner=_ix(),
                **kw,
                interventions=[
                    Rule(_policy_rule, name="rule", rule_kind="known"),
                    Stochastic(chance, name="course", density_kind="known"),
                ],
            )
            .fit(f, outcome="Y", treatment="A", covariates=["S"])
            .single()
        )
        nm = ("ey_regime[rule]", "ey_regime[course]")
        t = (pop(1, 0), pop(g, g))
    else:
        r = (
            TMLE(
                outcome_learner=_ix(),
                **kw,
                interventions=[Static(1), Rule(_policy_rule, name="rule", rule_kind="known")],
            )
            .fit(
                f, outcome="Y", treatment="A", covariates=["S", "S2"] if c == "two_parts" else ["S"]
            )
            .single()
        )
        nm = ("ey_regime[rule]", "ey_regime[always 1]")
        t = (
            (pop(1, 0), pop(1, 1))
            if c != "two_parts"
            else (0.97 * 0.2 + 0.01 * 0.3 + 0.02 * 0.2, 0.97 * 0.2 + 0.01 * 0.3 + 0.02 * 0.1)
        )

    if kind == "or":
        t = tuple(v / (1 - v) for v in t)
    return r, nm, t[0] / t[1], kind


def in12(h):
    return (np.asarray(h["S1"]) + np.asarray(h["S2"]) > 0).astype(float)


def in1(h):
    return (np.asarray(h["S1"]) > 0).astype(float)


def _nodes(c, rng):
    kind, n, pw, g1, g2, h1, h2 = NODES[c]
    kw = {
        "n_folds": 1,
        "simultaneous": False,
        "random_state": 0,
        "pseudo_learner": _px(),
        "treatment_learner": _lr(),
    }

    def D(nm, *r):
        return DynamicRegimen(nm, r, rule_kind="known")

    if kind == "empty":
        q = np.array(h2)
        S = rng.choice(3, n, p=[1 - sum(pw), *pw])
        A1 = rng.binomial(1, 0.5, n)
        A2 = rng.binomial(1, np.array(g1)[S])
        Y = rng.binomial(1, q[S, A2])
        p = np.array([1 - sum(pw), *pw])
        t1, t0 = p @ [q[0, 0], q[1, 1], q[2, 1]], p @ [q[0, 0], q[1, 1], q[2, 0]]
        f = pd.DataFrame({"S1": (S == 1) * 1, "S2": (S == 2) * 1, "A1": A1, "A2": A2, "Y": Y})
        return (
            LTMLE(
                {"one": D("one", 1, in12), "zero": D("zero", 1, in1)},
                reference="zero",
                outcome_learner=_lr(),
                **kw,
            ).fit(f, outcome="Y", treatment=("A1", "A2"), baseline=("S1", "S2")),
            ("one", "zero"),
            np.log(t1 / t0),
        )
    S = rng.binomial(1, pw, n)
    A1 = rng.binomial(1, np.array(g1)[S])
    A2 = rng.binomial(1, g2, n)
    h2 = np.array(h2)
    if kind == "second":
        Y = rng.binomial(1, h2[S, A2])
        f = pd.DataFrame({"S": S, "A1": A1, "A2": A2, "Y": Y})
        r = LTMLE(
            {"always": (1, 1), "adapt": D("adapt", 1, _policy_rule)},
            reference="always",
            outcome_learner=_ix(),
            **kw,
        ).fit(f, outcome="Y", treatment=("A1", "A2"), baseline=("S",))
        return (
            r,
            ("adapt", "always"),
            np.log((pw * h2[1, 0] + (1 - pw) * h2[0, 1]) / (pw * h2[1, 1] + (1 - pw) * h2[0, 1])),
        )
    h1 = np.array(h1)
    Y1 = rng.binomial(1, h1[S, A1])
    Y2 = np.maximum(Y1, rng.binomial(1, h2[S, A1]))
    f = pd.DataFrame({"S": S, "A1": A1, "A2": A2, "Y": Y2})
    out = "Y"
    if kind == "event":
        f = pd.DataFrame(
            {"S": S, "A1": A1, "Y1": Y1, "A2": np.where(Y1 == 1, np.nan, A2), "Y2": Y2}
        )
        out = ("Y1", "Y2")
    risk = 1 - (1 - h1) * (1 - h2)
    t1 = pw * risk[1, 0] + (1 - pw) * risk[0, 1]
    t0 = pw * risk[1, 1] + (1 - pw) * risk[0, 1]
    return (
        LTMLE(
            {"always": (1, 1), "adapt": D("adapt", _policy_rule, 1)},
            reference="always",
            outcome_learner=_ix(),
            **kw,
        ).fit(f, outcome=out, treatment=("A1", "A2"), baseline=("S",)),
        ("adapt", "always"),
        np.log(t1 / t0),
    )


SEPARABLE = (3000, 0.1, (0.5, 0.05), ((0.004, 0.004), (0.1, 0.04)), (0.02, 0.03))


def _risk(law, aD, aR, T=3):
    _n, pw, _g, h, d = law
    F = 0.0
    for s, w in ((0, 1 - pw), (1, pw)):
        S = w
        for _ in range(T):
            F += S * (1 - d[aD]) * h[s][aR]
            S *= (1 - d[aD]) * (1 - h[s][aR])
    return F


def _separable(rng):
    def model():
        return make_pipeline(PolynomialFeatures(3, interaction_only=True), _lr())

    n, pw, g, h, d = SEPARABLE
    h = np.array(h)
    d = np.array(d)
    W = rng.binomial(1, pw, n)
    A = rng.binomial(1, np.array(g)[W])
    t = np.full(n, 3)
    ev = np.zeros(n, int)
    on = np.ones(n, bool)
    for k in (1, 2, 3):
        D = on & (rng.random(n) < d[A])
        R = on & ~D & (rng.random(n) < h[W, A])
        t[D | R] = k
        ev[D] = 2
        ev[R] = 1
        on &= ~(D | R)
    r = CausalStudy(
        pd.DataFrame({"W": W, "A": A, "time": t, "event": ev}),
        design=TimeToEvent(
            time="time",
            event="event",
            treatment="A",
            baseline=("W",),
            grid=(1, 2, 3),
            causes={1: "relapse", 2: "death"},
        ),
    ).estimate(
        RegimeMean(
            {"arm0": 0, "split": Separable(arms={"relapse": 1, "death": 0}, first="death")},
            horizons=(3,),
        ),
        survival_model="hazard",
        targeting="one_step",
        outcome_learner=model(),
        treatment_learner=model(),
        censoring_learner=model(),
        cross_fit=False,
        random_state=0,
    )
    k1, k0 = (
        next(k for k in r.estimates if x in k and "relapse" in k and " vs " not in k)
        for x in ("split", "arm0")
    )
    return r, (k1, k0), _risk(SEPARABLE, 0, 1) / _risk(SEPARABLE, 0, 0), "rr"


def _stochastic(rng):
    n = 8000
    a = rng.binomial(1, [0.2, 0.5], (n, 2))
    q = np.array([0.0009, 0.0007, 0.0012, 0.2371])
    frame = pd.DataFrame(
        {
            "W": rng.normal(size=n),
            "A": a[:, 0],
            "B": a[:, 1],
            "L": rng.normal(size=n),
            "Y": rng.binomial(1, q[2 * a[:, 0] + a[:, 1]]),
        }
    )

    def regimen(name, probs):
        return DynamicRegimen(
            name,
            tuple(
                Stochastic(
                    lambda h, u=p: np.tile([1 - u, u], (len(h), 1)),
                    f"{name}{j}",
                    density_kind="known",
                )
                for j, p in enumerate(probs)
            ),
            rule_kind="known",
        )

    def risk(p):
        x, y = p
        return np.array([(1 - x) * (1 - y), (1 - x) * y, x * (1 - y), x * y]) @ q

    top, bottom = (0.4, 0.4), (0.9, 0.2)
    fit = LTMLE(
        {"one": regimen("one", top), "zero": regimen("zero", bottom)},
        reference="zero",
        n_folds=1,
        simultaneous=False,
        random_state=0,
        outcome_learner=_ix(),
        pseudo_learner=_px(),
        treatment_learner=DummyClassifier(),
    ).fit(frame, outcome="Y", treatment=("A", "B"), baseline=("W",), time_varying=((), ("L",)))
    return fit, ("ey_regimen[one]", "ey_regimen[zero]"), risk(top) / risk(bottom), "rr"


def _counterfactual(cell, one, zero, slopes, alpha):
    """One controlled omission on the fitted records, with all other groups intact."""
    # In part_first all gaps are at the first visit.
    early = (-slopes[1], -slopes[0]) if cell == "part_first" else slopes
    groups = _groups(one, zero, alpha, early)
    p = one.population
    views = []
    if cell not in ("shared_rare", "shared_event"):
        e, views = _shared_views(one, zero, alpha, slopes)
        if cell == "empty_shared":
            views = views[1:]
        groups.append((len(p.nodes) - 1, 1, e, 0.0))
    squares = sum(e**2 for _, _, e, _ in groups)
    signed = sum(sign * e for _, sign, e, _ in groups)
    credit = np.ones_like(p.weights)
    if cell != "two_stochastic":
        credit = np.minimum(1.0, np.divide(signed**2, squares, out=credit, where=squares > 0))
    parts = np.zeros(len(p.nodes))
    for k, _, e, bound in groups:
        parts[k] += max(0.0, bound - np.sum(credit * e**2) / p.weights.sum() ** 2)
    if views:
        used = credit * groups[-1][2] ** 2 / p.weights.sum() ** 2
        parts[-1] += max(sum(max(0.0, b - used[f].sum()) for f, b in view) for view in views)
    return float(np.sqrt(parts).sum() ** 2)


def _legacy_record(arm, b1, b0, alpha):
    """Earlier record with the joint chance, one initial residual and unit natural load."""
    p = arm.population
    node = p.nodes[0]
    q = arm.predictions[0]
    addition = 0.0
    for j in range(q.shape[1]):
        x = arm.chances[0][:, j]
        y = node.raw[:, j]
        mass = p.weights * abs(b1 * x + b0 * y)
        load = p.weights * (b1 * x / node.bounded[:, j] + b0)
        outcome = np.where(node.taken == j, p.outcome, np.nan)
        reach = max(
            _cuts(abs(load), mass, outcome, q[:, j], alpha), _reach(mass / y, mass, outcome, alpha)
        )
        error = load * (outcome - q[:, j])
        addition += max(0.0, (reach / reference_quantile(alpha)) ** 2 - np.nansum(error**2))
    return addition / p.weights.sum() ** 2


def _read(e, truth, *, label=None, hidden=False, baseline=None, alternative=None):
    """Keep all limits on the inference scale and score the public limits."""

    def limits(item):
        lo, hi = item.plugin_interval
        return np.log([lo, hi]) if e.scale == "ratio" else np.array([lo, hi])

    if e.scale == "ratio":
        truth = np.log(truth)
    old = replace(e, skew_interval=False, _contrast=None) if baseline is None else baseline
    none = replace(e, _contrast=replace(e._contrast, bound=0.0)) if e._contrast else e
    actual = limits(e)
    previous = limits(old)
    bare = limits(none)
    lost = not e.supplies_inference or not np.isfinite(actual).all()
    row = {
        "label": label or e.support.label,
        "lost": int(lost),
        "withheld": int(hidden),
        "flag": int(bool(e._flag)),
        "truth": truth,
        "estimate": e.inference_value,
        "se": e.plugin_std_error,
        "added": e._added,
    }

    def score(key, ends):
        lo, hi = ends
        row[key + "covered"] = int(lo <= truth <= hi)
        row[key + "below"] = int(truth < lo)
        row[key + "above"] = int(truth > hi)
        row[key + "length"] = hi - lo

    score("", [np.nan, np.nan] if hidden or lost else actual)
    score("today_", previous)
    score("none_", bare)
    score("shown_", actual)
    score("reverse_", 2 * e.inference_value - actual[::-1])
    if alternative is not None:
        score("mutation_", limits(alternative))
    return row


MUTATIONS = {"shared_rare", "shared_event", "part_first", "two_stochastic", "empty_shared"}


def _ratio(cell, rng):
    if cell in POINT:
        fit, names, truth, kind = _point(cell, rng)
    elif cell in NODES:
        fit, labels, log_truth = _nodes(cell, rng)
        names = [
            [k for k in fit.estimates if k.startswith(("ey", "risk_")) and x in k][-1]
            for x in labels
        ]
        truth, kind = np.exp(log_truth), "rr"
    elif cell == "separable_ratio":
        fit, names, truth, kind = _separable(rng)
    else:
        fit, names, truth, kind = _stochastic(rng)
    e = fit.ratio(*names, kind=kind)
    other = None
    if cell in MUTATIONS:
        a, b = (fit.estimates[k] for k in names)
        amount = _counterfactual(cell, a._record, b._record, (1 / a.psi, -1 / b.psi), e.alpha)
        other = replace(e, _contrast=replace(e._contrast, bound=amount))
    return {"ratio": _read(e, truth, alternative=other)}


def _mediation(cell, rng, seed):
    plain = cell.endswith("_plain")
    n, treatment, risk, change = (4000, 0.5, 0.004, 0.012) if plain else (2000, 0.3, 0.005, 0.015)
    w = rng.binomial(1, 0.5, n)
    a = rng.binomial(1, treatment, n)
    z = rng.binomial(1, 0.4 + 0.2 * a)
    m = rng.binomial(1, 0.3 + 0.2 * a)
    y = rng.binomial(1, risk + change * m)
    data = MediationData.from_design(
        pd.DataFrame({"W": w, "A": a, "Z": z, "M": m, "Y": y}).astype(float),
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M"],
        confounder="Z",
        family="binomial",
    )

    def model():
        return make_pipeline(
            PolynomialFeatures(2, interaction_only=True), LogisticRegression(C=1e4, max_iter=500)
        )

    def fit(**options):
        return MediationTMLE(
            outcome_learner=model(),
            treatment_learner=LogisticRegression(C=1e4),
            intermediate_learner=model(),
            mediated_treatment_learner=model(),
            mediated_intermediate_learner=model(),
            pseudo_learner=_px(),
            n_folds=10,
            random_state=seed,
            **options,
        ).fit(data)

    high, low = risk + change * 0.5, risk + change * 0.3
    out = {}
    if cell.startswith("mediation_"):
        for scale, truth in (("ratio", high / low), ("difference", high - low)):
            result = fit(scale=scale)
            out[scale] = _read(
                next(e for k, e in result.estimates.items() if k.startswith("iie")), truth
            )
    else:
        result = fit(functional="incremental", interventions=[Incremental(2.0)])
        for name, stem in (("direct", "de_"), ("indirect", "ie_"), ("total", "te_")):
            e = next(v for k, v in result.estimates.items() if k.startswith(stem))
            out[name] = _read(
                e,
                0.0
                if name == "direct"
                else (2 * treatment / (1 + treatment) - treatment) * (high - low),
            )
    return out


def _attributable(cell, rng, seed):
    edge = cell == "tilt_few"
    missing = edge or cell.startswith("paf_missing")
    plain = cell == "paf_missing_plain"
    median = cell == "paf_median"
    n = 4000 if cell == "paf_rare" else (3000 if missing and not edge else 2000)
    g = 0.4 if edge else 0.3 if plain else 0.04 if missing else 0.02
    p = 0.25 if edge else 0.5
    q = np.full((2, 2), 0.05)
    pi = np.ones((2, 2))
    if edge:
        q[1, 1] = 0.22
        pi[:] = 0.9
        pi[1, 1] = 0.01
    elif missing:
        q = np.outer([0.1, 0.2] if plain else [0.05, 0.05], [0.7, 1.3])
        pi = np.array([[0.9, 0.7], [0.7, 0.5]])
    elif cell == "paf_rare":
        q[1] = 0.15
    w = rng.binomial(1, p, n)
    a = rng.binomial(1, g, n)
    d = rng.binomial(1, pi[a, w])
    y = np.where(d, rng.binomial(1, q[a, w]), np.nan)
    fit = (
        TMLE(
            outcome_learner=_ix() if missing else _lr(),
            treatment_learner=_lr(),
            missingness_learner=_ix(),
            cross_fit=median,
            n_folds=5,
            repeats=3 if median else 1,
            simultaneous=False,
            random_state=seed,
            estimands=("ey0", "ey_obs", "paf", "par"),
        )
        .fit(
            pd.DataFrame({"Y": y, "A": a, "W": w, "R": d}),
            delta="R" if missing else None,
            outcome="Y",
            treatment="A",
            covariates=["W"],
        )
        .single()
    )
    keys = [k for k in fit.estimates if k.startswith(("par", "paf"))]
    gammas = [2.0] if edge else [-1.0, 1.0, 2.0] if missing else []
    if gammas:
        table = missingness_tilt(fit, gammas, estimands=keys).to_frame()
    out = {}
    for gamma in gammas if edge else [0.0, *gammas]:
        means = (pi * q + (1 - pi) * expit(logit(q) + gamma)) @ [1 - p, p]
        obs = means @ [1 - g, g]
        es = (
            fit.estimates
            if not gamma
            else _targeted_tilt(
                fit, [_tilt_targets(fit)[k] for k in keys], gamma, {0.0: 1.0, 1.0: 1.0}
            )
        )
        for key in keys:
            stem = key[:3]
            if edge and stem == "paf":
                continue
            truth = obs - means[0] if stem == "par" else 1 - means[0] / obs
            e = es[key]
            label = None
            old = other = None
            if median:
                parts = [
                    {key: replace(draw.estimates[key], _contrast=None, skew_interval=False)}
                    for draw in fit._repeats
                ]
                baseline = median_estimates(parts)[key]
                old = replace(
                    e,
                    variance=baseline.variance
                    * (1 if e.leverage is None else e.leverage.multiplier),
                    skew_interval=False,
                    _split_added=False,
                )
            if gamma:
                label = table.loc[
                    (table.gamma == gamma) & (table.estimand == key), "interval_status"
                ].iloc[0]
            elif cell == "paf_missing":
                ref = next(x for k, x in es.items() if k.startswith(("ey0", "ey[")))
                mu = es["ey_obs"].psi
                slopes = (-1.0, 1.0) if stem == "par" else (-1 / mu, ref.psi / mu**2)
                amount = _legacy_record(ref._record, *slopes, e.alpha)
                other = replace(e, _contrast=replace(e._contrast, bound=amount))
            name = stem + (f"_{gamma:g}" if gamma else "")
            out[name] = _read(
                e,
                truth,
                label=label,
                hidden=label == "few_responders",
                baseline=old,
                alternative=other,
            )
    return out


READS = dict.fromkeys((*POINT, *NODES, "two_stochastic", "separable_ratio"), ("ratio",))
READS.update(
    {"mediation_rare": ("ratio", "difference"), "incremental_rare": ("direct", "indirect", "total")}
)
for _name in ("paf_hidden", "paf_median", "paf_rare", "paf_missing", "paf_missing_plain"):
    READS[_name] = ("paf", "par") + (
        tuple(f"{s}_{g}" for g in (-1, 1, 2) for s in ("paf", "par")) if "missing" in _name else ()
    )
READS["tilt_few"] = ("par_2",)
READS["mediation_plain"] = READS["mediation_rare"]
READS["incremental_plain"] = READS["incremental_rare"]
MEDIATION = {name for name in READS if name.startswith(("mediation_", "incremental_"))}

TODAY = {
    "skewed",
    "skewed_or",
    "hidden_side",
    "empty_side",
    "two_parts",
    "natural",
    "part_first",
    "early_event",
    "shared_event",
    "separable_ratio",
    "paf_hidden",
    "paf_median",
    "paf_missing",
}
LONGITUDINAL = {*NODES, "two_stochastic", "separable_ratio"}


def run_key(cell, index, *, smoke):
    """Each key owns its sample and fold seed. A failed key still occupies every read."""
    if not 0 <= index < REPLICATES:
        raise ValueError("index outside design")
    stream = np.random.SeedSequence(
        [SMOKE_SEED if smoke else SEED, tuple(READS).index(cell), index]
    )
    sample, fold = stream.spawn(2)
    rng = np.random.default_rng(sample)
    seed = int(fold.generate_state(1)[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if cell.startswith("paf") or cell == "tilt_few":
                rows = _attributable(cell, rng, seed)
            elif cell in MEDIATION:
                rows = _mediation(cell, rng, seed)
            else:
                rows = _ratio(cell, rng)
        except Exception as exc:
            rows = {
                name: {
                    "lost": 1,
                    "withheld": 0,
                    "flag": 0,
                    "label": "lost",
                    "error": type(exc).__name__ + ": " + str(exc)[:200],
                }
                for name in READS[cell]
            }
    if set(rows) != set(READS[cell]):
        raise ValueError("read missing")
    return [
        {"cell": cell, "read": key, "index": index, "smoke": smoke, **row}
        for key, row in rows.items()
    ]


def bounds(k, n):
    if not n:
        return np.nan, np.nan
    return (
        float(beta_quantile(0.005, k, n - k + 1)) if k else 0.0,
        float(beta_quantile(0.995, k + 1, n - k)) if k < n else 1.0,
    )


def gates(cell, read, rows):
    """Read the scored denominator including lost fits and all required controls."""
    if (
        len(rows) != REPLICATES
        or set(rows["index"]) != set(range(REPLICATES))
        or rows.smoke.any()
        or set(rows.cell) != {cell}
        or set(rows["read"]) != {read}
    ):
        raise ValueError("need all registered keys of one read")
    edge = cell == "tilt_few"
    eligible = ~((rows.withheld == 1) & (rows.lost == 0)) if edge else np.ones(len(rows), bool)
    d = rows.loc[eligible]
    n = len(d)

    def column(name, frame=d):
        series = frame.get(name, pd.Series(0.0, index=frame.index))
        ok = frame.lost == 0
        if name in ("covered", "above", "below"):
            ok &= frame.withheld == 0
        return series.astype(float).fillna(0.0).where(ok, 0.0)

    def lower(name):
        return bounds(int(column(name).sum()), n)[0]

    valid = (rows.lost == 0) & (rows.withheld == 0)
    summary = {
        "eligible": n,
        "lost": int(rows.lost.sum()),
        "withheld": rows.withheld.mean(),
        "labels": rows.label.value_counts().to_dict(),
        "length": rows.loc[valid, "length"].mean() if valid.any() else np.nan,
    }
    covered = column("covered")
    if cell in MEDIATION:
        summary["coverage_by_label"] = covered.groupby(d.label).mean().to_dict()
    lo, hi = bounds(int(covered.sum()), n)
    summary.update(
        coverage=covered.mean(), lower=lo, upper=hi, below=lower("below"), above=lower("above")
    )
    if cell in LONGITUDINAL:
        summary.update(flagged=d.flag.mean(), unflagged_coverage=covered[d.flag == 0].mean())
    if read.startswith("paf_"):
        return summary, {}
    checks = {
        "floor": lo >= 0.92,
        "below": summary["below"] <= 0.04,
        "above": summary["above"] <= 0.04,
    }
    if cell in ("large", "two_ways", "hidden_side"):
        denominator = "none_length" if cell == "hidden_side" else "today_length"
        ratio = (
            (rows.loc[valid, "length"] / rows.loc[valid, denominator]).mean()
            if valid.any()
            else np.nan
        )
        summary["length_ratio"] = ratio
        if cell == "hidden_side":
            checks["length"] = 1.34 <= ratio <= 1.51
        else:
            checks["ceiling"] = hi <= 0.98
            checks["length"] = ratio <= (1.03 if cell == "large" else 1.05)
    controls = []
    if cell in TODAY or (cell, read) in (
        ("incremental_rare", "direct"),
        ("mediation_rare", "ratio"),
    ):
        controls.append("today")
    if cell in MUTATIONS - {"empty_shared"}:
        controls.append("mutation")
    if edge:
        controls.append("shown")
    for control in controls:
        label = control + "_floor"
        summary[label] = bounds(int(column(control + "_covered", rows).sum()), len(rows))[0]
        checks[label] = summary[label] < 0.92
    paired = []
    if cell == "tilt":
        paired = [("today", "below", 0.03), ("reverse", "below", 0.01)]
    if cell == "paf_rare":
        paired = [("today", "above", 0.02)]
    if cell == "empty_shared":
        paired = [("mutation", "below", 0.01)]
    if cell == "paf_missing":
        if read in ("par", "paf"):
            paired = [("mutation", "above", 0.01)]
        if read == "par_2":
            paired = [("none", "above", 0.03)]
    for control, side, margin in paired:
        diff = column(control + "_" + side) - column(side)
        value = diff.mean() - norm.ppf(0.995) * diff.std(ddof=1) / np.sqrt(n)
        summary[control + "_gain"] = value
        checks[control + "_gain"] = value > margin
    return summary, checks


def summarize(rows):
    if set(rows["cell"]) != set(READS):
        raise ValueError("missing or unknown cell")
    output = []
    for cell, reads in READS.items():
        block = rows.loc[rows.cell == cell]
        if set(block["read"]) != set(reads):
            raise ValueError("missing or unknown read")
        for name in reads:
            summary, checks = gates(cell, name, block[block["read"] == name])
            output.append(
                {
                    "cell": cell,
                    "read": name,
                    **summary,
                    "checks": checks,
                    "passed": all(checks.values()) if checks else None,
                }
            )
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", type=int)
    mode.add_argument("--shard", nargs=3, metavar=("CELL", "START", "STOP"))
    mode.add_argument("--score", nargs="+", type=Path)
    args = parser.parse_args()
    if args.score:
        result = summarize(pd.concat([pd.read_csv(p) for p in args.score], ignore_index=True))
        result.to_csv(args.output, index=False, lineterminator="\n", mode="x")
        if not result.passed.dropna().all():
            raise SystemExit(1)
        return
    jobs = (
        [(cell, 0, args.smoke) for cell in READS]
        if args.smoke is not None
        else [(args.shard[0], int(args.shard[1]), int(args.shard[2]))]
    )
    rows = []
    for cell, start, stop in jobs:
        if not 0 <= start < stop <= REPLICATES:
            raise ValueError("bad shard")
        t = time.process_time()
        wall = time.perf_counter()
        for index in range(start, stop):
            rows.extend(run_key(cell, index, smoke=bool(args.smoke)))
        print(
            cell,
            stop - start,
            round(time.process_time() - t, 4),
            round(time.perf_counter() - wall, 4),
            flush=True,
        )
    pd.DataFrame(rows).to_csv(args.output, index=False, lineterminator="\n", mode="x")


if __name__ == "__main__":
    main()
