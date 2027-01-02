"""Gated design for correlated differences. Smoke draws never publish study rows."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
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
from tests.parallel import STUDY_JOBS
from tests.studies import x334_gates
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts, replication
from tests.studies.evidence.properties import PropertyCell
from tests.studies.evidence.registry import X334_MODULES, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, sample_seed

LAWS = {
    "half_hidden": ([0.3, 0.2], [0.3, 0.3], [0.7, 0.5], [0.007, 0.004, 0.001, 0.006]),
    "none_hidden": (
        [0.7, 0.7, 0.7],
        [0.7, 0.6, 0.9],
        [0.3, 0.7, 0.4],
        [0.005, 0.164, 0.004, 0.018, 0.001, 0.031, 0.039, 0.03],
    ),
}


STOCHASTIC = {
    **{k: v[1:] for k, v in LAWS.items()},
    "two_stochastic": ([0.72, 0.58], [0.58, 0.72], [0.56, 0.0007, 0.0016, 0.22]),
}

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
    "half_hidden": 3000,
    "none_hidden": 3000,
}
FLOOR_ONLY = x334_gates.FLOOR_ONLY
PRIMARY_N = SIZES["primary"]
PRIMARY_REPLICATES = 4000
PROPERTY_CELLS = {"contrast_interval": tuple(cell for cell in SIZES if cell != "primary")}
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
FAILURE_BOUND = 0.01
CONFIGURATION = {"sizes": SIZES, "tilts": TILTS, "subsets": SUBSETS}
STUDY = StudyRecord(
    name="Correlated contrast interval",
    slug="correlated-contrast-interval",
    artifacts=Path(__file__).resolve().parents[1] / "canonical" / "correlated_contrast_interval",
    document="docs/technical-reference/method-evidence/correlated-contrast-interval.md",
    anchor="correlated-contrast-interval",
    scenarios={"primary": ("difference",)},
    n=PRIMARY_N,
    replicates=PRIMARY_REPLICATES,
    property_cells=PROPERTY_CELLS,
    properties_module="tests.studies.correlated_contrast_interval",
    # The declared calibration and tail gates replace generic bias and SE tests.
    reported_scenarios=frozenset({"primary"}),
    seed=33419501,
    resampling_seed=33419502,
    runner_module="tests.studies.correlated_contrast_interval",
    modules=X334_MODULES,
    named_sample_streams=True,
    property_artifacts=("gates.csv", "details.parquet"),
    publication_policy="gated",
    failure_bound={"cleverly": FAILURE_BOUND},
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
    return frame, truth, plans, outcome, pseudo, treatment


def _fit_longitudinal(frame, truth, plans, outcome, pseudo, treatment):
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
    return frame, truth, reverse, list(cov), outcome, treatment, kwargs, known


def _fit_point(frame, truth, reverse, cov, outcome, treatment, kwargs, known):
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


def _sample(cell, n, seed):
    sample = _longitudinal if cell in ("policy_pair", "two_stochastic") else _point
    return sample(cell, np.random.default_rng(seed), n)


def draw_from_seed(scenario, n, seed):
    frame, truth, *_ = _sample(scenario, n, seed)
    return frame, {"difference": truth}


def draw_scenario(scenario, n, replicate):
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def measure(cell, replicate, drawn, e, truth):
    """Read an already fitted contrast, retaining the paired controls."""
    shown = e.supplies_inference and np.isfinite(e.ci).all()
    low, high = e.ci if shown else (np.nan, np.nan)
    row = {
        "implementation": STUDY.implementation,
        "scenario": cell,
        "replicate": replicate,
        "n": len(drawn[0]),
        "estimand": "difference",
        "truth": truth,
        "estimate": e.psi,
        "inference_estimate": e.psi,
        "inference_scale": "identity",
        "initial_estimate": np.nan,
        "std_error": e.std_error if shown else e.plugin_std_error,
        "ci_lower": low,
        "ci_upper": high,
        "interval_scale": e.interval_scale,
        "label": e.support.label,
        "withheld": int(not shown),
        "covered": 0,
        "below": False,
        "above": False,
        "length": np.nan,
    }
    if not shown:
        return row
    a, b = e._private_arms()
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

    row.update(
        correlation=r, acceleration=e.acceleration, effective_df=e.effective_df, added=e._added
    )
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
        row[prefix + "covered"] = int(low <= truth <= high)
        row[prefix + "below"] = truth < low
        row[prefix + "above"] = truth > high
        row[prefix + "length"] = high - low
    return row


def _draw(key):
    return _sample(key[0], key[2], replicate_seed(STUDY, key[0], key[1]))


def _primary(key, drawn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e, truth = _fit_point(*drawn)
    return [measure(key[0], key[1], drawn, e, truth)]


def draw_and_fit(*, replicates, n, n_jobs=STUDY_JOBS) -> replication.PhaseResult:
    """The primary fits, for a replay of the committed rows. ``x334_driver`` runs the study."""
    outcomes = replication.fit_primary(
        [("primary", rep, n) for rep in range(replicates)],
        _primary,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    rows = pd.DataFrame([row for batch in outcomes.kept for row in batch])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])


def count(cell):
    return 20000 if cell == "thin_tilt" else PRIMARY_REPLICATES


@dataclass(frozen=True)
class ContrastLaw:
    name: str

    def truth(self):
        cell = self.name
        if cell in TILTS:
            _, g, q1, q0, odds = TILTS[cell]
            value = (odds * g / (odds * g + 1 - g) - g) * (q1 - q0)
        elif cell == "low_correlation":
            value = 0.8 * 0.95 * (0.01 - 0.1) - 0.2 * 0.05 * (0.40 - 0.01)
        elif cell in SUBSETS:
            _, fraction, _, q1, q0 = SUBSETS[cell]
            value = fraction * (q1 - q0)
        elif cell == "policy_pair":
            value = _policy_truth()
        elif cell in ("two_stochastic", "half_hidden", "none_hidden"):
            p, q, risk = STOCHASTIC[cell]

            def mean(policy):
                return sum(
                    r * np.prod(np.where(path, policy, 1 - np.array(policy)))
                    for path, r in zip(product((0, 1), repeat=len(policy)), risk, strict=True)
                )

            value = mean(p) - mean(q)
        else:
            value = {
                "static_pair": -0.07,
                "two_ways": 0.38 * 0.03,
                "two_parts": -0.002,
                "tied_parts": 0.0,
            }[cell]
        # These laws are written static-first. The fitted contrast reports
        # the rule (or course) first, as in _fit_point.
        if cell in SUBSETS or cell in {"two_parts", "two_ways"}:
            value = -value
        return {"difference": value}


def declared_cells():
    """Every property law and its replication budget, including the synthetic differential."""
    return tuple(
        PropertyCell(
            property="contrast_interval",
            cell=cell,
            dgp=ContrastLaw(cell),
            role="control" if cell in x334_gates.CONTROLS else "positive",
            outcome_learner=lambda: None,
            treatment_learner=lambda: None,
            n=SIZES[cell],
            replicates=count(cell),
            seed=sample_seed(STUDY, "contrast_interval", cell, 0),
            estimand="difference",
        )
        for cell in PROPERTY_CELLS["contrast_interval"]
    )


# Statistic, threshold and direction for every gate. A strict control must fail
# the corresponding floor or tail test, including at a discrete endpoint.
def _limits(cell):
    if cell in x334_gates.CONTROLS:
        limits = {"floor": (0.92, "<")}
        if cell == "two_stochastic":
            limits["plain"] = (0.92, "<")
        return limits
    limits = {"floor": (0.92, ">=")}
    if cell in FLOOR_ONLY:
        limits["none"] = (0.92, "<")
        if cell == "two_stochastic":
            limits["plain"] = (0.92, "<")
        if cell == "low_correlation":
            limits["mover"] = (0.92, "<")
    else:
        limits.update(ceiling=(0.98, "<="), below=(0.040, "<="), above=(0.040, "<="))
    if cell in ("hidden_side", "two_ways"):
        limits["length"] = (1.5 if cell == "hidden_side" else 1.03, "<=")
    if cell in ("rare_tilt", "rare_tilt_down"):
        limits["mover"] = (0.040, ">")
    if cell == "small_tilt":
        limits["length"] = (1.5, ">")
    if cell == "thin_tilt":
        limits.update(wald_above=(0.015, ">"), reverse_above=(0.010, ">"))
    return limits


def _readings(cell, rows, requested):
    return {r["gate"]: r["value"] for r in x334_gates.contrast(cell, rows, requested, STUDY)}


def _judge(cell, name, value):
    threshold, op = _limits(cell)[name]
    slack = value - threshold if op.startswith(">") else threshold - value
    return pf.Judged(float(slack), bool(slack >= 0 if "=" in op else slack > 0))


def gates(cell, rows):
    values = _readings(cell, rows, count(cell))
    checks = {name: _judge(cell, name, value).passed for name, value in values.items()}
    checks["failure_bound"] = count(cell) - len(rows) <= pf.allowed(FAILURE_BOUND, count(cell))
    return checks


def summarize_properties(rows):
    summary, rates = property_verdicts.apply_shared_verdicts(rows, STUDY, rate_labels=())
    for index, line in summary.iterrows():
        cell = line.cell
        block = rows.loc[rows.cell == cell]
        requested = int(block.requested_replicates.iloc[0])
        if len(block) + int(line.failed_replicates) != requested:
            raise ValueError("incomplete replicate keys")
        values = _readings(cell, block, requested)
        checks = []
        for name, value in values.items():
            passed = _judge(cell, name, value).passed
            summary.at[index, name] = value
            summary.at[index, name + "_passed"] = int(passed)
            checks.append(passed)
        summary.at[index, "passed"] = all(checks)
    return property_verdicts.finish(summary, rates)


def _clause(name):
    def applies(ctx, row):
        return name in _limits(row.cell)

    def read(ctx, row):
        return _judge(row.cell, name, row[name])

    def candidates(ctx, row):
        # The declared loss convention is already in the published statistic.
        return [("lost fits counted by gate", read(ctx, row))]

    statistic = "S7" if name.endswith("_above") else "S9m" if name == "length" else "S2"
    return pf.Clause(name, statistic, applies, read, candidates, imputation=pf.SUPPORT)


def _x334_clause(name):
    def applies(ctx, row):
        return row.gate == name and name in _limits(row.label)

    def read(ctx, row):
        threshold, op = _limits(row.label)[name]
        slack = row.value - threshold if op.startswith(">") else threshold - row.value
        return pf.Judged(float(slack), bool(slack >= 0 if "=" in op else slack > 0))

    def candidates(ctx, row):
        return [("lost fits counted by gate", read(ctx, row))]

    statistic = "S7" if name.endswith("_above") else "S9m" if name == "length" else "S2"
    return pf.Clause(name, statistic, applies, read, candidates, imputation=pf.SUPPORT)


PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({"x334_contrast"}),
        shared="x334_gates.contrast",
        clauses=tuple(
            _x334_clause(name) for name in sorted({k for cell in SIZES for k in _limits(cell)})
        ),
    ),
    x334_gates.supplementary_rule(),
    pf.FamilyRule(
        families=frozenset(PROPERTY_CELLS),
        shared="correlated_contrast_interval.summarize_properties",
        clauses=tuple(
            _clause(name) for name in sorted({k for cell in SIZES for k in _limits(cell)})
        ),
    ),
)
