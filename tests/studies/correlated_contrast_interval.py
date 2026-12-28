"""Gated design for correlated differences. Smoke draws never publish study rows."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.estimators import TMLE
from cleverly.inference import implied_correlation, mover_ci, skew_widened_ci
from cleverly.inference._hidden import _groups
from cleverly.interventions import Incremental, Rule, Static, Stochastic
from cleverly.longitudinal import LTMLE, DynamicRegimen
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.properties import mean_difference_interval
from tests.studies.evidence.registry import StudyRecord

TILTS = {
    "primary": (4000, 0.5, 0.045, 0.0045, 2.0),
    "rare_tilt": (4000, 0.5, 0.045, 0.0045, 2.0),
    "rare_tilt_down": (20000, 0.5, 0.0091, 0.00091, 0.5),
    "small_tilt": (1000, 0.5, 0.4, 0.3, 1.05),
    "thin_tilt": (4000, 0.05, 0.07, 0.021, 1.25),
}
SUBSETS = {
    "subset_pair": (1000, 0.1, 0.5, 0.15, 0.10),
    "hidden_side": (6000, 0.1, 0.1, 0.03, 0.05),
    "graded_pair": (6000, 0.1, 0.1, 0.03, 0.05),
    "empty_side": (6000, 0.008, 0.05, 0.4, 0.1),
    "low_correlation": (4000, 0.2, 0.05, 0.4, 0.01),
}
SIZES = {
    **{k: v[0] for k, v in {**TILTS, **SUBSETS}.items()},
    "policy_pair": 3000,
    "static_pair": 2000,
    "two_parts": 6000,
    "tied_parts": 6000,
    "two_ways": 2000,
    "two_stochastic": 3000,
}
FLOOR_ONLY = {
    "hidden_side",
    "empty_side",
    "graded_pair",
    "two_parts",
    "tied_parts",
    "low_correlation",
    "two_stochastic",
}
STUDY = StudyRecord(
    name="Correlated contrast interval",
    slug="correlated-contrast-interval",
    artifacts=Path(__file__).resolve().parents[1] / "canonical" / "correlated_contrast_interval",
    document="docs/technical-reference/method-evidence/correlated-contrast-interval.md",
    anchor="correlated-contrast-interval",
    scenarios=dict.fromkeys(SIZES, ("difference",)),
    n=4000,
    scenario_n=SIZES,
    replicates=4000,
    seed=3341026,
    resampling_seed=3341027,
    runner_module="tests.studies.correlated_contrast_interval",
    modules=("tests/studies/correlated_contrast_interval.py",),
    publication_policy="gated",
    failure_bound={"cleverly": 0.01},
)


def _logistic():
    return LogisticRegression(C=1e6, max_iter=500)


def _interactions(model):
    return make_pipeline(PolynomialFeatures(2, interaction_only=True, include_bias=False), model)


@lru_cache
def _policy_truth():
    # Under A1=1 the difference is zero above the decision threshold.
    def conditional(w):
        def integrand(l):
            eta = -3.4 + 0.5 * w + 0.8 * l + 0.3
            return (expit(eta + 1.6) - expit(eta)) * norm.pdf(l - 0.4 * w + 0.4)

        return norm.pdf(w) * quad(integrand, -np.inf, -0.4)[0]

    return quad(conditional, -np.inf, np.inf)[0]


def _longitudinal(cell, rng, n):
    w = rng.normal(size=n)
    if cell == "policy_pair":
        a = rng.binomial(1, expit(0.3 * w))
        l = 0.4 * w - 0.4 * a + rng.normal(size=n)
        b = rng.binomial(1, expit(0.3 * l + 0.3 * a))
        q = expit(-3.4 + 0.5 * w + 0.8 * l + 1.6 * b + 0.3 * a)

        def decision(h):
            return (np.asarray(h["L2"]) > -0.4).astype(float)

        plans = {"one": (1, 1), "zero": DynamicRegimen("zero", (1, decision), rule_kind="known")}
        truth = _policy_truth()
        outcome, pseudo, treatment = _logistic(), LinearRegression(), _logistic()
    else:
        a, b = rng.binomial(1, [0.2, 0.3], (n, 2)).T
        l = rng.normal(size=n)
        risks = np.array([[0.56, 0.0007], [0.0016, 0.22]])
        q = risks[a, b]

        def plan(name, p):
            return DynamicRegimen(
                name,
                tuple(
                    Stochastic(
                        lambda h, u=u: np.tile([1 - u, u], (len(h), 1)),
                        f"{name}{k}",
                        density_kind="known",
                    )
                    for k, u in enumerate(p)
                ),
                rule_kind="known",
            )

        def mean(x, y):
            return np.array([1 - x, x]) @ risks @ np.array([1 - y, y])

        plans = {"one": plan("one", (0.72, 0.58)), "zero": plan("zero", (0.58, 0.72))}
        truth = mean(0.72, 0.58) - mean(0.58, 0.72)
        outcome, pseudo, treatment = (
            _interactions(_logistic()),
            _interactions(LinearRegression()),
            DummyClassifier(),
        )
    frame = pd.DataFrame({"W": w, "A1": a, "L2": l, "A2": b, "Y": rng.binomial(1, q)})
    fit = LTMLE(
        plans,
        reference="zero",
        n_folds=1,
        simultaneous=False,
        random_state=0,
        outcome_learner=outcome,
        pseudo_learner=pseudo,
        treatment_learner=treatment,
    ).fit(frame, outcome="Y", treatment=("A1", "A2"), baseline=("W",), time_varying=((), ("L2",)))
    return next(e for k, e in fit.estimates.items() if k.startswith("ate")), truth


def _point(cell, rng, n):
    kwargs, known = {}, {}
    outcome, treatment = _interactions(_logistic()), _logistic()
    x = rng.normal(size=n)
    cov = {"W": x}
    reverse = None
    if cell in TILTS:
        _, g, q1, q0, odds = TILTS[cell]
        a = rng.binomial(1, g, n)
        risk = np.where(a, q1, q0)
        truth = (odds * g / (odds * g + 1 - g) - g) * (q1 - q0)
        known = {"treatment_probabilities": {0: "g0", 1: "g1"}}
        kwargs["incremental"] = [Incremental(1.0), Incremental(odds)]
        outcome = _logistic()
    elif cell == "static_pair":
        w = rng.binomial(1, 0.2, n)
        a = rng.binomial(1, 0.3 + 0.2 * w)
        risk = np.where(w, 0.80 - 0.35 * a, 0.01)
        truth = -0.07
        cov = {"W": w}
    elif cell == "two_ways":
        cov = {"X": rng.uniform(size=n)}
        a = rng.binomial(1, 0.5, n)
        risk = np.where(a, 0.13, 0.10)
        truth = 0.38 * 0.03
        outcome = _logistic()
        kwargs["interventions"] = [
            Rule(lambda h: (np.asarray(h["X"]) < 0.4).astype(float), name="one", rule_kind="known"),
            Rule(
                lambda h: (np.asarray(h["X"]) > 0.98).astype(float), name="two", rule_kind="known"
            ),
        ]
        reverse = "[two"
    else:
        if cell in ("two_parts", "tied_parts"):
            tied = cell == "tied_parts"
            parts = [0.0033, 0.05] if tied else [0.01, 0.02]
            k = rng.choice(3, n, p=[1 - sum(parts), *parts])
            s = k != 0
            cov = {"S": s.astype(float), "B": (k == 1).astype(float)}
            if tied:
                cov["V"] = x
                treatment = DummyClassifier()
            a = rng.binomial(1, np.full(n, 0.1) if tied else np.array([0.1, 0.5, 0.05])[k])
            risk = (
                np.array([0.2, 0.95, 0.04])[k]
                if tied
                else np.where(k == 1, 0.3, np.where((k == 2) & (a == 1), 0.1, 0.2))
            )
            truth = 0.0 if tied else -0.002
        else:
            _, fraction, g, q1, q0 = SUBSETS[cell]
            s = rng.binomial(1, fraction, n)
            cov = {"S": s}
            a = rng.binomial(1, g, n)
            risk = np.where(s, np.where(a, q1, q0), 0.2)
            truth = fraction * (q1 - q0)
        rule = Rule(
            lambda h: (np.asarray(h["S"]) == 0).astype(float), name="rule", rule_kind="known"
        )
        kwargs["interventions"] = [Static(1), rule]
        reverse = "[rule"
        if cell == "graded_pair":

            def graded(h):
                prob = np.where(np.asarray(h["S"]), 0.0, 0.99)
                return np.column_stack([1 - prob, prob])

            kwargs["interventions"] = [
                Static(1),
                Stochastic(graded, name="graded", density_kind="known"),
            ]
            reverse = "[graded"
        if cell == "low_correlation":
            risk = np.where(s, risk, np.where(a, 0.01, 0.10))
            truth = 0.8 * 0.95 * (0.01 - 0.1) - 0.2 * 0.05 * (0.40 - 0.01)
            kwargs["interventions"] = [
                rule,
                Stochastic(
                    lambda h: np.tile([0.95, 0.05], (len(h), 1)),
                    name="course",
                    density_kind="known",
                ),
            ]
            reverse = "[course"
    frame = pd.DataFrame(dict(Y=rng.binomial(1, risk), A=a, **cov))
    if known:
        frame["g0"], frame["g1"] = 1 - g, g
    result = (
        TMLE(
            outcome_learner=outcome,
            treatment_learner=treatment,
            cross_fit=False,
            simultaneous=False,
            estimands=None,
            random_state=0,
            **kwargs,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=list(cov), **known)
        .single()
    )
    e = next(v for k, v in result.estimates.items() if k.startswith("ate"))
    return e, -truth if reverse and reverse in e.name else truth


def draw(cell, replicate):
    rng = np.random.default_rng([STUDY.seed, list(SIZES).index(cell), replicate])
    fit = _longitudinal if cell in ("policy_pair", "two_stochastic") else _point
    e, truth = fit(cell, rng, SIZES[cell])
    if not e.supplies_inference or not np.isfinite(e.ci).all():
        return {"lost": True, "covered": False}
    a, b = e.components
    r = implied_correlation(e._default_variance(), e._arm_variance(a), e._arm_variance(b))
    mover = mover_ci(a.psi, a.ci, b.psi, b.ci, correlation=r)
    se = np.sqrt(e.variance)
    plain = 0.0
    if cell == "two_stochastic":
        plain = sum(
            max(0.0, bound - np.sum(resid**2) / e.n**2)
            for _, _, resid, bound in _groups(a._record, b._record, e.alpha)
        )

    def skew(variance, sign=1):
        return skew_widened_ci(
            e.psi, np.sqrt(variance), e.alpha, df=e.effective_df, acceleration=sign * e.acceleration
        )

    row = {
        "lost": False,
        "estimate": e.psi,
        "truth": truth,
        "std_error": e.std_error,
        "correlation": r,
        "acceleration": e.acceleration,
        "effective_df": e.effective_df,
        "added": e._added,
    }
    intervals = {
        "": e.ci,
        "mover_": mover,
        "wald_": e.psi + np.array([-1, 1]) * norm.isf(0.025) * se,
    }
    if e.interval_scale == "skew_t":
        intervals.update(
            none_=skew(e.variance), reverse_=skew(e.variance, -1), plain_=skew(e.variance + plain)
        )
    for prefix, (low, high) in intervals.items():
        row[prefix + "covered"] = low <= truth <= high
        row[prefix + "below"] = truth < low
        row[prefix + "above"] = truth > high
        row[prefix + "length"] = high - low
    return row


def gates(cell, rows):
    if len(rows) != STUDY.replicates or not rows.replicate.is_unique:
        raise ValueError("incomplete replicate keys")

    def cp(name):
        return clopper_pearson(int(rows[name].sum()), len(rows), confidence_level=0.99)

    coverage = cp("covered")
    checks = {"floor": coverage.low >= 0.92}
    if cell in FLOOR_ONLY:
        checks["none"] = cp("none_covered").low < 0.92
        if cell == "two_stochastic":
            checks["plain"] = cp("plain_covered").low < 0.92
        if cell == "low_correlation":
            checks["mover"] = cp("mover_covered").low < 0.92
    else:
        checks.update(
            ceiling=coverage.high <= 0.98,
            below=cp("below").low <= 0.040,
            above=cp("above").low <= 0.040,
        )
    if cell in ("hidden_side", "two_ways"):
        checks["length"] = rows.length.mean() / rows.none_length.mean() <= (
            1.5 if cell == "hidden_side" else 1.03
        )
    if cell in ("rare_tilt", "rare_tilt_down"):
        checks["mover"] = cp("mover_below" if cell == "rare_tilt" else "mover_above").low > 0.040
    if cell == "small_tilt":
        checks["length"] = rows.mover_length.mean() / rows.length.mean() > 1.5
    if cell == "thin_tilt":
        for key, threshold in (("wald_above", 0.015), ("reverse_above", 0.010)):
            delta = (rows[key].astype(float) - rows.above.astype(float)).fillna(0)
            checks[key] = (
                mean_difference_interval(
                    delta.to_numpy(),
                    replicates=STUDY.margins.bootstrap_replicates,
                    confidence_level=0.99,
                    seed=STUDY.resampling_seed,
                ).low
                > threshold
            )
    return checks


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    failed = []
    for cell in SIZES:
        records = []
        for rep in range(STUDY.replicates):
            try:
                row = draw(cell, rep)
            except Exception as exc:
                row = {"lost": True, "covered": False, "error": repr(exc)}
            records.append(dict(replicate=rep, **row))
        rows = pd.DataFrame(records)
        rows.to_parquet(output / f"{cell}.parquet", index=False)
        failed.extend((cell, k) for k, v in gates(cell, rows).items() if not v)
    if failed:
        raise RuntimeError(f"failed gates {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        for cell in SIZES:
            result = draw(cell, 0)
            print(
                cell,
                result.get("truth"),
                result.get("estimate"),
                result.get("added"),
                result["lost"],
            )
    else:
        run(args.output)
