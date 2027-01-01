"""The clustered arm correction on fitted estimates and on contrasts built from them (X313).

Each fit is read back row by row. The residual part of an arm, ``w h (Y - Q*)`` times ``n / W`` and
the arm's slope, is written out here from the fit's propensity and targeted regression, and so is
the plug-in part. Their sum has to be the stored influence curve, which fixes the scale of every
arm: an ATT's share of treated weight, the slope of an attributable risk or fraction, the outcome's
range and the fold weights. The multiplier and the degrees of freedom are then compared with a dense
calculation on those rows.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import TMLE, AdaptiveIPTW, _arm_leverage, iptw
from cleverly.estimators.serialize import dumps, loads
from cleverly.estimators.tmle import _stored_variance
from cleverly.inference import influence
from cleverly.inference.cluster import cluster_terms, deciding_clusters_df, fold_cluster_terms
from cleverly.inference.multiplier import simultaneous_bands
from cleverly.interventions import Rule, Static
from cleverly.sensitivity import marginal, omitted_variable_bounds

pytestmark = pytest.mark.filterwarnings("ignore")

NAMES = ("ate", "ey1", "ey0", "att", "atc", "par", "paf", "rr", "or")


@functools.cache
def _frame(outcome: str, by_cluster: bool = False, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(8, 30, 24)
    g = np.repeat(np.arange(24), sizes)
    n = g.size
    x = rng.normal(size=n)
    shared = 0.4 * rng.normal(size=24)[g]
    if by_cluster:
        a = rng.permutation((np.arange(24) % 3 == 0).astype(int))[g]
    else:
        a = rng.binomial(1, 1.0 / (1.0 + np.exp(0.9 - 0.7 * x + shared)))
    index = -0.2 + 0.5 * a + 0.6 * x + shared
    y: Any
    if outcome == "binary":
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-index)))
    else:
        y = np.clip(20.0 + 6.0 * index + 4.0 * rng.normal(size=n), 0.0, 40.0)
    s = rng.binomial(1, 0.4 + 0.2 * (g % 2))
    w = np.exp(0.5 * rng.normal(size=n))
    # Every cluster at one total weight, which fold evaluation needs, over unequal row counts.
    even = w / np.bincount(g, weights=w)[g]
    return pd.DataFrame({"y": y, "a": a, "x": x, "s": s, "w": w, "even": even, "g": g}).assign(
        p1=0.35, p0=0.65
    )


@functools.cache
def _fit(
    kind: str = "plain", outcome: str = "binary", by_cluster: bool = False, repeats: int = 1
) -> Any:
    names = (
        NAMES if outcome == "binary" else tuple(n for n in NAMES if n not in ("paf", "rr", "or"))
    )
    options: dict[str, Any] = {"cross_fit": False}
    roles: dict[str, Any] = {}
    covariates = ["x"]
    if kind == "weighted":
        roles["weights"] = "w"
    if kind == "strata":
        names = ("ate", "ey1", "ey0")
        roles["strata"] = ["s"]
        covariates = ["x", "s"]
    if kind == "folds":
        names = ("ate", "ey1", "ey0", "par", "paf", "ey_obs")
        options = {"cross_fit": True, "n_folds": 5, "cv_evaluation": True}
        roles["weights"] = "even"
    if kind == "jackknife":
        names = ("ate", "ey1", "ey0", "att")
        options = {"cross_fit": True, "n_folds": 5, "cluster_variance": "jackknife"}
    if kind == "crossfit":
        options = {"cross_fit": True, "n_folds": 5, "repeats": repeats}
    if kind == "known":
        names = ("ate", "att", "atc")
        options["conditional_form"] = "known_score"
        roles["treatment_probabilities"] = {1: "p1", 0: "p0"}
    if kind == "regimes":
        options["interventions"] = [
            Static(1, name="treat"),
            Static(0, name="ctrl"),
            Rule(
                lambda frame: (np.asarray(frame["x"]) > -1.0).astype(int),
                name="most",
                rule_kind="known",
            ),
        ]
    else:
        options["estimands"] = names
    return (
        TMLE(
            outcome_learner=LogisticRegression(max_iter=1000)
            if outcome == "binary"
            else LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            simultaneous=False,
            **options,
        )
        .fit(
            _frame(outcome, by_cluster),
            outcome="y",
            treatment="a",
            covariates=covariates,
            id="g",
            **roles,
        )
        .single()
    )


class Rows:
    """One fitted estimate row by row: its residual parts and its plug-in part."""

    def __init__(self, fit: Any, name: str) -> None:
        self.fit, self.name = fit, name
        self.estimate = fit.estimates[name]
        data, repeat = fit.data, fit.repeats[0]
        self.cluster = np.unique(np.asarray(data.cluster), return_inverse=True)[1]
        self.n = data.n
        self.w = np.asarray(data.weights, dtype=float)
        a = np.asarray(data.treatment, dtype=float)
        y = np.asarray(data.outcome, dtype=float)
        stem, _, label = name.partition("[")
        scope = np.ones(self.n, bool)
        if label:
            code = {data.stratum_label(c): c for c in range(data.n_strata)}[label.rstrip("]")]
            scope = np.asarray(data.strata) == code
        group = stem if stem in ("att", "atc") else "mean"
        fluctuation = repeat.fluctuations[group]
        unscale = repeat.nuisance.scaler.unscale_levels
        q = {arm: np.asarray(unscale(v)) for arm, v in fluctuation.targeted.arms.items()}
        observed = np.asarray(unscale(fluctuation.targeted.observed))
        mechanism = _stored_variance(repeat.fluctuations)
        config, prop = fit.config, repeat.nuisance.propensity
        bounds = config.g_bounds_conditional if group != "mean" else config.g_bounds
        if mechanism is None:
            g = np.asarray(repeat.nuisance.bounded_propensity(bounds))
        else:
            g = mechanism.conditional if group != "mean" else mechanism.mean
        column = {arm: g[:, prop.column_for(arm)] for arm in (0.0, 1.0)}
        # (arm, clever covariate) of the estimate's blocks.
        one, zero = (1.0, 1.0 / column[1.0]), (0.0, 1.0 / column[0.0])
        flat = np.ones(self.n)
        blocks = {
            "ey1": [one],
            "ey0": [zero],
            "ate": [one, zero],
            "rr": [one, zero],
            "or": [one, zero],
            "par": [zero],
            "paf": [zero],
            "att": [(1.0, flat), (0.0, column[1.0] / column[0.0])],
            "atc": [(1.0, column[0.0] / column[1.0]), (0.0, flat)],
        }[stem]
        self.mass = self.w * scope
        # The rows whose weight the residual part divides by. A known-score curve centres on the
        # declared propensity's mass in their place.
        divided = self.mass
        if stem in ("att", "atc"):
            arm = 1.0 if stem == "att" else 0.0
            divided = self.mass * (a == arm)
            declared = fit.config.conditional_form == "known_score"
            self.mass = self.mass * column[arm] if declared else divided
        partition = self.estimate.partition
        self.folds = None if partition is None else [np.asarray(i) for i in partition.folds]
        scale = np.full(self.n, self.n / self.mass.sum())
        blocks_of = [np.arange(self.n)] if self.folds is None else self.folds
        for index in blocks_of:
            scale[index] = self.n / (len(blocks_of) * self.mass[index].sum())

        weigh = np.full(self.n, self.n / divided.sum())
        for index in blocks_of:
            weigh[index] = self.n / (len(blocks_of) * divided[index].sum())
        self.scale, self.weigh = scale, weigh
        # The fold weights of the residual part, 1 without folds.
        self.relative = weigh * divided.sum() / self.n

        def mean(values: np.ndarray) -> np.ndarray:
            out = np.zeros(self.n)
            for index in blocks_of:
                out[index] = np.average(values[index], weights=self.mass[index])
            return out

        mu = {arm: mean(q[arm]) for arm in q}
        ey = mean(y)
        slopes = {
            "ey1": [1.0],
            "ey0": [1.0],
            "ate": [1.0, -1.0],
            "att": [1.0, -1.0],
            "atc": [1.0, -1.0],
            "par": [-1.0],
            "paf": [-1.0 / ey],
            "rr": [1.0 / mu[1.0][0], -1.0 / mu[0.0][0]],
            "or": [1.0 / (m[0] * (1.0 - m[0])) * s for m, s in ((mu[1.0], 1.0), (mu[0.0], -1.0))],
        }[stem]
        self.arms = []
        self.residual = []
        for (arm, h), slope in zip(blocks, slopes, strict=True):
            mask = scope & (a == arm)
            self.arms.append((slope, mask, h))
            self.residual.append(slope * weigh * self.w * h * mask * (y - observed))
        centred = {arm: q[arm] - mu[arm] for arm in q}
        plug = {
            "ey1": centred[1.0],
            "ey0": centred[0.0],
            "ate": centred[1.0] - centred[0.0],
            "att": centred[1.0] - centred[0.0],
            "atc": centred[1.0] - centred[0.0],
            "par": (y - ey) - centred[0.0],
            "paf": -centred[0.0] / ey + mu[0.0] * (y - ey) / ey**2,
            "rr": centred[1.0] / mu[1.0] - centred[0.0] / mu[0.0],
            "or": centred[1.0] / (mu[1.0] * (1 - mu[1.0]))
            - centred[0.0] / (mu[0.0] * (1 - mu[0.0])),
        }[stem]
        self.plug = scale * self.mass * plug
        # The curve reads the mechanism fitted for the variance, not the one of the targeting
        # step, so its residual part has a small nonzero mean, which the stored curve removes.
        centre = np.sum(self.residual, axis=0)
        strata = np.zeros(self.n, int) if data.strata is None else np.asarray(data.strata)
        for index in blocks_of:
            for code in np.unique(strata[index][scope[index]]):
                rows = index[strata[index] == code]
                self.plug[rows] -= self.w[rows] * (centre[rows].sum() / self.w[rows].sum())

        if self.folds is not None:
            # A fold-evaluated curve is centred at the average of the fold estimates. The
            # variance centres it again inside each fold, so the level of a fold is not read.
            for index in self.folds:
                gap = np.asarray(self.estimate.influence_curve)[index].sum()
                gap -= (centre + self.plug)[index].sum()
                self.plug[index] += self.w[index] * gap / self.w[index].sum()

    @property
    def curve(self) -> np.ndarray:
        return np.sum(self.residual, axis=0) + self.plug

    def by_cluster(self, values: np.ndarray) -> np.ndarray:
        return np.bincount(self.cluster, weights=values)

    def terms(self, curve: np.ndarray) -> np.ndarray:
        if self.folds is None:
            return cluster_terms(curve, self.cluster, self.mass).variance
        return fold_cluster_terms(curve, self.folds, self.cluster, self.mass).variance

    @functools.cached_property
    def h(self) -> np.ndarray:
        """The matrix of the variance terms, one cluster's total moved at a time."""
        j = int(self.cluster.max()) + 1
        base = self.terms(self.curve)
        columns = []
        for g in range(j):
            moved = self.curve.copy()
            moved[np.flatnonzero(self.cluster == g)[0]] += 1.0
            columns.append(self.terms(moved) - base)
        return np.column_stack(columns)


def dense(inputs: list[tuple[float, Rows]], corrected: bool = True) -> dict[str, float]:
    """The correction of ``sum_i g_i psi_i`` from the rows of its inputs."""
    first = inputs[0][1]
    n, j = first.n, first.h.shape[0]
    terms = sum(g * rows.h @ rows.by_cluster(rows.curve) for g, rows in inputs)
    # The arms: one entry per block of rows and weight, at the sum of its gradients.
    merged: dict[bytes, list[Any]] = {}
    for g, rows in inputs:
        for slope, mask, clever in rows.arms:
            key = (rows.w * clever * mask * rows.scale).tobytes()
            merged.setdefault(key, [0.0, rows, mask, clever])[0] += g * np.ones(n) * slope
    base = float(np.sum(terms**2))
    plug, decided = np.array(terms), np.zeros(j)
    factors, parts, blocks, levels = [], [], [], []
    indicator = np.equal.outer(np.arange(j), first.cluster).astype(float)
    for by_row, rows, mask, clever in merged.values():
        # A fold-evaluated estimate is the mean of the folds', so the arm's pooled fit moves it by
        # the mean slope. A fold's own slope scales the rows of that fold, also where the mean is
        # 0, so the residuals are taken at the largest one.
        blocks_of = [np.arange(n)] if rows.folds is None else rows.folds
        slope = float(np.max(np.abs(by_row)))
        if slope < 1e-7:
            continue
        moved = abs(float(np.mean([by_row[index][0] for index in blocks_of]))) / slope
        of_fold = by_row / slope
        y = np.asarray(rows.fit.data.outcome, dtype=float)
        wh = rows.w * clever * mask
        relative = of_fold * rows.relative
        fit = np.diag(wh) - np.outer(wh * clever, wh) / (wh @ clever)
        square = float(np.sum(wh**2))
        totals = indicator @ (relative[:, None] * fit)
        covariance = totals @ totals.T / square
        group = rows.name.split("[")[0]
        fluctuation = rows.fit.repeats[0].fluctuations[group if group in ("att", "atc") else "mean"]
        observed = np.asarray(
            rows.fit.repeats[0].nuisance.scaler.unscale_levels(fluctuation.targeted.observed)
        )
        total = rows.by_cluster(of_fold * rows.weigh * wh * (y - observed))
        q = rows.by_cluster((relative * wh) ** 2) / square
        spread = float(np.trace(rows.h @ covariance @ rows.h.T))
        level = spread / moved**2 if moved > 1e-12 else math.inf
        variance = float(total @ total) / max(float(np.trace(covariance)), 0.5 * float(q.sum()))
        own = slope * rows.h @ total
        plug = plug - own
        levels.append(level)
        factors.append(min(max(1.0 / level, 1.0), 2.0))
        parts.append(float(own @ own))
        blocks.append(slope**2 * variance * rows.h @ covariance @ rows.h.T)
        decided += slope**2 * variance * q
    weight = np.array([abs(g) for g, _ in inputs])
    share = weight @ np.stack([r.by_cluster(r.mass) / r.mass.sum() for _, r in inputs])
    share = share / weight.sum()
    curve = np.zeros(n)
    # The plug-in part is centred on the mean mass, over the clusters any input reads.
    mass = np.zeros(n)
    for g in range(j):
        mass[np.flatnonzero(first.cluster == g)[0]] = share[g]
    stand_in = object.__new__(Rows)
    stand_in.__dict__.update(cluster=first.cluster, mass=mass, folds=first.folds)
    probe = np.array(sum(rows.curve for _, rows in inputs))
    stand_in.residual, stand_in.plug = [probe], curve
    scale = np.ones(j)
    if first.folds is not None:
        for index in first.folds:
            held = np.unique(first.cluster[index])
            scale[held] = 1.0 / (len(first.folds) * share[held].sum())
    # Every part of a fraction's curve carries its fold's 1 / E[Y], so the plug-in part does.
    varied = [np.ones(j) for _ in inputs]
    for k, (_, rows) in enumerate(inputs):
        if rows.name.startswith("paf") and rows.folds is not None:
            by_row = np.ones(n) * rows.arms[0][0]
            by_row = by_row / np.mean([by_row[index][0] for index in rows.folds])
            varied[k] = rows.by_cluster(by_row) / np.bincount(rows.cluster)
    scale = scale * (weight @ np.stack(varied)) / weight.sum()
    rest = stand_in.h @ np.diag((scale * share) ** 2) @ stand_in.h.T
    v_p = float(plug @ plug) / float(np.trace(rest))
    blocks.append(v_p * rest)
    decided += v_p * (scale * share) ** 2
    bounded = min(
        base + sum((m - 1.0) * part for m, part in zip(factors, parts, strict=True)),
        max(factors, default=1.0) * base,
    )
    m = [*factors, 1.0] if corrected else [1.0] * len(blocks)
    mean = sum(a * float(np.trace(b)) for a, b in zip(m, blocks, strict=True))
    spread = sum(
        (m[i] ** 2 if i == k else 1.0) * float(np.sum(p * r))
        for i, p in enumerate(blocks)
        for k, r in enumerate(blocks)
    )
    return {
        "base": base / n**2,
        "multiplier": bounded / base if corrected else 1.0,
        "unbounded": 1.0 + sum((a - 1.0) * b for a, b in zip(factors, parts, strict=True)) / base,
        "largest": max(factors, default=1.0),
        "d1": mean**2 / spread,
        "d2": deciding_clusters_df(decided),
    }


def _agrees(record: Any, exact: dict[str, float], rel: float = 1e-8) -> None:
    assert record.multiplier == pytest.approx(exact["multiplier"], rel=rel)
    df = max(min(record.label_count - 1.0, exact["d1"], exact["d2"]), 1.0)
    assert record.df == pytest.approx(df, rel=rel)
    assert record.cluster_df == pytest.approx(min(exact["d1"], exact["d2"]), rel=rel)


CASES = [
    *[("plain", "binary", name) for name in NAMES],
    *[("plain", "continuous", name) for name in ("ate", "ey1", "att", "atc", "par")],
    *[("weighted", "binary", name) for name in NAMES],
    *[("strata", "binary", name) for name in ("ate[s=0]", "ey1[s=1]", "ate")],
    *[("folds", "binary", name) for name in ("ate", "ey1", "ey0", "par", "paf")],
    *[("known", "binary", name) for name in ("att", "atc")],
]


@pytest.mark.parametrize(("kind", "outcome", "name"), CASES)
def test_a_fitted_estimate_takes_the_dense_correction(kind: str, outcome: str, name: str) -> None:
    fit = _fit(kind, outcome)
    rows = Rows(fit, name)
    estimate, record = rows.estimate, rows.estimate.leverage
    # The rows are the stored curve, so each residual part is on the curve's scale.
    np.testing.assert_allclose(rows.curve, estimate.influence_curve, atol=1e-9 * rows.n)
    for arm, residual in zip(record.arms, rows.residual, strict=True):
        np.testing.assert_allclose(
            arm.gradient * arm.clusters.total,
            rows.by_cluster(residual),
            atol=1e-8 * np.max(np.abs(residual)),
        )
    exact = dense([(1.0, rows)])
    assert record.total_variance == pytest.approx(exact["base"], rel=1e-10)
    assert estimate.variance == pytest.approx(exact["base"] * exact["multiplier"], rel=1e-8)
    _agrees(record, exact)
    assert estimate.effective_df <= record.df


def test_a_fold_evaluated_known_score_effect_weighs_folds_by_the_arm() -> None:
    """The residual part of each fold divides by the treated rows there, and the curve is centred
    on the declared propensity's mass. Fold weights read off that mass miss the totals."""
    rng = np.random.default_rng(12)
    g = np.repeat(np.arange(24), 20)
    # Every cluster holds the same covariate values, so its declared mass is the same, as a
    # fold-evaluated fit needs. The treated rows still differ by cluster and by fold.
    x = np.concatenate([rng.permutation(np.linspace(-1.9, 1.9, 20)) for _ in range(24)])
    one = special.expit(-0.4 + 0.5 * x)
    a = rng.binomial(1, one)
    y = rng.binomial(1, special.expit(-0.2 + 0.5 * a + 0.6 * x + 0.5 * rng.normal(size=24)[g]))
    frame = pd.DataFrame({"y": y, "a": a, "x": x, "g": g, "p1": one, "p0": 1.0 - one})
    fit = (
        TMLE(
            outcome_learner=LogisticRegression(),
            n_folds=5,
            cv_evaluation=True,
            conditional_form="known_score",
            simultaneous=False,
            random_state=0,
            estimands=("att",),
        )
        .fit(
            frame,
            outcome="y",
            treatment="a",
            covariates=["x"],
            treatment_probabilities={1: "p1", 0: "p0"},
            id="g",
        )
        .single()
    )
    rows = Rows(fit, "att")
    for arm, residual in zip(rows.estimate.leverage.arms, rows.residual, strict=True):
        exact = rows.by_cluster(residual)
        size = np.max(np.abs(exact))
        np.testing.assert_allclose(arm.gradient * arm.clusters.total, exact, atol=1e-8 * size)
        wrong = exact * rows.by_cluster(rows.scale / rows.weigh) / np.bincount(rows.cluster)
        assert np.max(np.abs(wrong - exact)) > 1e-3 * size
    # The covariance of the totals reads the same fold weights as the totals do.
    _agrees(rows.estimate.leverage, dense([(1.0, rows)]))


def test_the_scale_of_each_arm_is_needed() -> None:
    """The mutations: an attributable risk or fraction at slope 1, an ATT at the whole mass, and a
    continuous outcome at range 1. Each leaves part of the arm's residual in the plug-in part, and
    moves the degrees of freedom."""
    for outcome, name, wrong in (
        ("binary", "par", -1.0),
        ("binary", "paf", None),
        ("binary", "att", None),
        ("continuous", "ate", 1.0 / 40.0),
    ):
        fit = _fit("plain", outcome)
        rows = Rows(fit, name)
        record = rows.estimate.leverage
        factor = wrong
        if name == "paf":
            factor = -float(np.mean(fit.data.outcome))
        if name == "att":
            factor = float(np.mean(np.asarray(fit.data.treatment) == 1))
        arms = [
            influence.replace(
                arm, clusters=influence.replace(arm.clusters, total=factor * arm.clusters.total)
            )
            for arm in record.arms
        ]
        item = influence.ClusterInput(
            1.0,
            arms[0].clusters.centring,
            arms[0].clusters.read,
            totals=rows.by_cluster(rows.curve),
        )
        form = influence.ClusterForm([item], [(arm.gradient, arm.clusters) for arm in arms])
        assert abs(min(form.reference_df, form.deciding_df) / record.cluster_df - 1.0) > 0.005, name


@pytest.mark.parametrize(
    ("kind", "names", "gradient"),
    [
        ("plain", ("att", "ate"), (1.0, -1.0)),
        ("plain", ("ey1", "ey0"), (1.0, -1.0)),
        ("plain", ("att", "atc"), (0.5, 0.5)),
        ("weighted", ("att", "ate"), (1.0, -1.0)),
        ("strata", ("ate[s=0]", "ate[s=1]"), (1.0, -1.0)),
        ("strata", ("ate[s=0]", "ate"), (1.0, -1.0)),
        ("folds", ("ate", "ey0"), (1.0, 2.0)),
        ("folds", ("paf", "par"), (1.0, -1.0)),
        ("folds", ("paf", "ey0"), (1.0, 3.0)),
    ],
)
def test_a_contrast_reads_each_input_at_its_own_centring(
    kind: str, names: tuple[str, str], gradient: tuple[float, float]
) -> None:
    fit = _fit(kind)
    weights = np.array(gradient)
    built = fit.contrast(lambda p: weights @ np.asarray(p), list(names), gradient=lambda p: weights)
    exact = dense([(g, Rows(fit, name)) for g, name in zip(gradient, names, strict=True)])
    assert built.leverage.total_variance == pytest.approx(exact["base"], rel=1e-10)
    _agrees(built.leverage, exact)


@pytest.mark.parametrize("off", [0.0, 1e-9, 1e-7, 1e-3, 0.1])
@pytest.mark.parametrize("third", [False, True])
def test_an_arm_whose_mean_slope_cancels_keeps_its_fold_slopes(off: float, third: bool) -> None:
    """``paf + k ey0`` at ``k`` near the mean of ``1 / E_v[Y]`` does not move with the arm's pooled
    fit, but the arm's residuals still vary in each fold. A third input adds to all of them."""
    fit = _fit("folds")
    mean = -fit["paf"].leverage.arms[0].gradient
    names, weights = ["paf", "ey0"], np.array([1.0, mean * (1.0 + off)])
    if third:
        names, weights = [*names, "par"], np.array([*weights, 0.5])
    built = fit.contrast(lambda p: weights @ np.asarray(p), names, gradient=lambda p: weights)
    exact = dense([(g, Rows(fit, name)) for g, name in zip(weights, names, strict=True)])
    assert len(built.leverage.arms) == 1
    _agrees(built.leverage, exact, rel=1e-6)


def test_an_input_without_an_arm_is_plug_in() -> None:
    """``ey1 - ey_obs`` corrects its treated arm alone, as the attributable risk corrects its
    reference arm. The natural-course mean has no record."""
    fit = (
        TMLE(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            simultaneous=False,
            estimands=("ey1", "ey0", "ey_obs", "par"),
        )
        .fit(_frame("binary"), outcome="y", treatment="a", covariates=["x"], id="g")
        .single()
    )
    assert fit["ey_obs"].leverage is None
    treated = fit.contrast(lambda p: p[0] - p[1], ["ey1", "ey_obs"])
    assert [arm.key for arm in treated.leverage.arms] == ["arm:1"]
    assert treated.leverage.multiplier <= treated.leverage.arms[0].factor(0.0)
    risk = fit.contrast(lambda p: p[0] - p[1], ["ey_obs", "ey0"])
    assert risk.leverage.multiplier == pytest.approx(fit["par"].leverage.multiplier, rel=1e-8)
    assert risk.leverage.df == pytest.approx(fit["par"].leverage.df, rel=1e-8)
    assert risk.ci == pytest.approx(fit["par"].ci, rel=1e-6)


def test_the_bound_holds_a_contrast_whose_inputs_share_rows() -> None:
    """The residual parts of an ATT and an ATE largely cancel in the base variance and not in the
    added term. The unbounded sum passes the largest factor, which the reported one never does."""
    fit = _fit("plain", by_cluster=True)
    inputs = [(1.0, Rows(fit, "att")), (-1.0, Rows(fit, "ate"))]
    exact = dense(inputs)
    assert exact["unbounded"] > 1.05 * exact["largest"]
    built = fit.contrast(lambda p: p[0] - p[1], ["att", "ate"])
    assert built.leverage.multiplier == pytest.approx(exact["largest"], rel=1e-8)


def test_regimes_that_share_rows_take_the_bounded_form() -> None:
    fit = _fit("regimes")
    apart = fit.contrast(lambda p: p[0] - p[1], ["ey_regime[ctrl]", "ey_regime[treat]"])
    fitted = fit["ate_regime[ctrl vs treat]"]
    assert apart.leverage.multiplier == pytest.approx(fitted.leverage.multiplier, rel=1e-8)
    assert apart.leverage.df == pytest.approx(fitted.leverage.df, rel=1e-8)
    names = ["ey_regime[most]", "ey_regime[treat]"]
    shared = fit.contrast(lambda p: p[0] - p[1], names)
    assert fit["ate_regime[most vs treat]"].leverage is None
    assert shared.leverage.multiplier >= 1.0
    assert shared.leverage.multiplier <= max(arm.factor(0.0) for arm in shared.leverage.arms)


def test_a_contrast_of_an_unreadable_record_takes_no_factor() -> None:
    """A record without cluster totals gives no parts to correct. The contrast takes the smallest
    df of its inputs, and never the factor of independent rows (the mutation)."""
    fit = _fit("plain")
    one, zero = fit["ey1"], fit["ey0"]
    arms = tuple(influence.replace(arm, clusters=None) for arm in one.leverage.arms)
    broken = influence.replace(one, leverage=influence.replace(one.leverage, arms=arms))
    cluster = np.asarray(fit.data.cluster)
    record = influence.shared_leverage([broken, zero], [1.0, -1.0], cluster=cluster)
    assert record.multiplier == 1.0
    assert record.df == min(one.leverage.df, zero.leverage.df)
    with pytest.raises(ValueError, match="cluster="):
        influence.shared_leverage([one, zero], [1.0, -1.0])


@pytest.mark.parametrize("by_cluster", [False, True])
def test_no_clustered_estimate_takes_the_factor_of_independent_rows(by_cluster: bool) -> None:
    """The mutation control of the row: the replaced rule multiplied the whole variance by
    ``(c + 1) / (c - 1)`` or more."""
    fit = _fit("plain", by_cluster=by_cluster)
    for estimate in fit.estimates.values():
        record = estimate.leverage
        assert record.cluster_multiplier is not None and record.cluster_df is not None
        replaced = [
            influence.replace(arm, clusters=None).factor(record.allowance) for arm in record.arms
        ]
        assert record.multiplier < min(replaced) - 0.01
        assert record.multiplier == record.cluster_multiplier


def test_the_count_floor_labels_and_does_not_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    """One cluster treats 110 of its 1000 rows, and the 23 others 35 of 70. Its treated rows weigh
    9 against 2, so the arm's variance count is below 2 at about 200 effective rows. The estimate
    is labelled for it, and its factor and its df are not held at 3 and at 1 as the replaced rule
    held them."""
    rng = np.random.default_rng(11)
    g = np.r_[np.zeros(1000, int), np.repeat(np.arange(1, 24), 70)]
    a = np.r_[np.arange(1000) < 110, np.tile(np.arange(70) < 35, 23)].astype(int)
    x = (g == 0) + 0.01 * rng.normal(size=g.size)
    y = rng.binomial(1, 0.4 + 0.2 * a)
    frame = pd.DataFrame({"y": y, "a": a, "x": x, "g": g})

    def fit() -> Any:
        return (
            TMLE(
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(C=1e4, max_iter=1000),
                cross_fit=False,
                simultaneous=False,
                estimands=("ey1", "ey0"),
            )
            .fit(frame, outcome="y", treatment="a", covariates=["x"], id="g")
            .single()
        )

    fitted = fit()
    one, zero = fitted["ey1"], fitted["ey0"]
    assert one.leverage.concentrated and not zero.leverage.concentrated
    note = _arm_leverage.CONCENTRATED_LEVERAGE_NOTE.split(" (")[0]
    assert note in one.support.reason and note not in (zero.support.reason or "")
    assert "degree of freedom" not in note
    assert one.leverage.multiplier <= 2.0
    assert one.leverage.df == max(one.leverage.cluster_df, 1.0)
    assert one.leverage.df > 1.0
    # The mutation: where no share counts as concentrated the label goes, and the interval stays.
    monkeypatch.setattr(_arm_leverage, "ARM_LEVERAGE_COUNT_FLOOR", 0.0)
    bare = fit()["ey1"]
    assert note not in (bare.support.reason or "")
    assert bare.ci == one.ci


def test_the_label_of_a_losing_draw_reaches_contrasts_and_the_saved_result() -> None:
    """One cluster holds an arm in one of five draws, whose multiplier is not the largest."""
    rng = np.random.default_rng(280)
    g = np.repeat(np.arange(100), 20)
    centre = rng.normal(size=100)
    x = centre[g] + 0.3 * rng.normal(size=g.size)
    a = rng.binomial(1, special.expit(1.6 * centre))[g]
    y = rng.binomial(1, special.expit(-0.3 + 0.4 * a + 0.5 * x + 0.4 * rng.normal(size=100)[g]))
    fit = (
        TMLE(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(C=1e4, max_iter=1000),
            cross_fit=True,
            n_folds=5,
            repeats=5,
            random_state=0,
            simultaneous=False,
            estimands=("ate", "ey1", "ey0"),
        )
        .fit(
            pd.DataFrame({"y": y, "a": a, "x": x, "g": g}),
            outcome="y",
            treatment="a",
            covariates=["x"],
            id="g",
        )
        .single()
    )
    assert fit["ate"].leverage.leverage_count < _arm_leverage.ARM_LEVERAGE_COUNT_FLOOR
    assert not fit["ate"].leverage.concentrated
    for result in (fit, loads(dumps(fit))):
        built = result.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"])
        for estimate in (result["ate"], built, result.ratio("ey1", "ey0")):
            assert estimate.inference == "sparse_arm_plugin"
            assert estimate.support.label == "experimental"
            assert estimate.leverage.leverage_count < _arm_leverage.ARM_LEVERAGE_COUNT_FLOOR


def test_a_concentrated_draw_labels_a_repeated_estimate() -> None:
    """The arms of the draw with the largest multiplier give the record. A draw in which one
    cluster holds an arm labels the estimate also where its multiplier is not the largest."""
    fit = _fit("crossfit", repeats=3)
    counts = fit.estimator._correction_counts(fit)
    reference = fit.estimator._leverage_reference(fit.data, fit.estimates)
    draws = [draw.estimates for draw in fit._repeats]
    bare = {"ate": influence.without_leverage(fit["ate"])[0]}
    records = [
        _arm_leverage._record(draw["ate"], [count["ate"]], None, reference)[0]
        for draw, count in zip(draws, counts, strict=True)
    ]
    loser = int(np.argmin([record.multiplier for record in records]))

    def corrected(counted: Any) -> Any:
        return _arm_leverage.with_arm_leverage(
            bare,
            counted,
            cross_fit=True,
            classification=None,
            draws=draws,
            reference=reference,
        )["ate"]

    plain = corrected(counts)
    assert plain.inference == "influence_curve"
    held = counts[loser]["ate"]
    arm = influence.replace(held.arms[0], leverage=0.9, leverage_square=0.9)
    changed = [dict(count) for count in counts]
    changed[loser]["ate"] = held._replace(arms=(arm, *held.arms[1:]))
    labelled = corrected(changed)
    assert labelled.inference == "sparse_arm_plugin"
    assert not labelled.leverage.concentrated
    assert labelled.ci == plain.ci


def test_a_concentrated_draw_labels_a_repeated_estimate_of_independent_rows() -> None:
    """The unclustered record reads the leverage count of every draw too."""
    frame = _frame("binary", False, 3)
    fit = (
        TMLE(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=True,
            n_folds=3,
            repeats=3,
            random_state=0,
            simultaneous=False,
            estimands=("ate",),
        )
        .fit(frame, outcome="y", treatment="a", covariates=["x"])
        .single()
    )
    held = [count["ate"] for count in fit.estimator._correction_counts(fit)]
    plain = _arm_leverage._record(fit["ate"], held, None, None)[0]
    each = [_arm_leverage._record(fit["ate"], [count], None, None)[0] for count in held]
    loser = int(np.argmin([record.multiplier for record in each]))
    # At a small slope the arm takes a small share, so its draw does not give the arms.
    arm = influence.replace(held[loser].arms[0], leverage=0.9, leverage_square=0.9, gradient=1e-3)
    held[loser] = held[loser]._replace(arms=(arm, *held[loser].arms[1:]))
    changed = _arm_leverage._record(fit["ate"], held, None, None)[0]
    assert not changed.concentrated
    assert plain.leverage_count > _arm_leverage.ARM_LEVERAGE_COUNT_FLOOR
    assert changed.leverage_count == pytest.approx(arm.leverage_count)
    assert changed.leverage_count < _arm_leverage.ARM_LEVERAGE_COUNT_FLOOR


def test_an_arm_of_an_unread_gradient_is_kept() -> None:
    """A NaN slope drops no arm: the record then reads its counts and not a factor of 1."""
    fit = _fit()
    cluster = np.asarray(fit.data.cluster)
    ate = fit["ate"]
    arms = tuple(influence.replace(arm, gradient=float("nan")) for arm in ate.leverage.arms)
    broken = influence.replace(ate, leverage=influence.replace(ate.leverage, arms=arms))
    built = influence.shared_leverage([broken], [1.0], cluster=cluster)
    assert built is not None
    assert len(built.arms) == len(arms)
    assert built.multiplier > 1.0
    assert np.isfinite(built.cluster_df)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_contrast_with_an_undefined_gradient_is_refused(value: float) -> None:
    fit = _fit()
    with pytest.raises(ValueError, match="gradient"):
        fit.contrast(lambda p: p[0], ["ate"], gradient=lambda p: np.array([value]))


def test_an_arm_that_cancels_under_a_numerical_gradient_is_dropped() -> None:
    """``ate - ey1`` is ``-ey0``. A gradient taken numerically leaves the treated arm a slope of
    about 1e-10, whose factor would then loosen the bound of the variance."""
    bound = 0
    for seed in range(12):
        fit = (
            TMLE(
                outcome_learner=LogisticRegression(max_iter=1000),
                treatment_learner=LogisticRegression(max_iter=1000),
                cross_fit=False,
                simultaneous=False,
                estimands=("ate", "ey1", "ey0"),
            )
            .fit(_frame("binary", True, seed), outcome="y", treatment="a", covariates=["x"], id="g")
            .single()
        )
        built = fit.contrast(lambda p: p[1] - p[0], ["ate", "ey1"]).leverage
        assert len(built.arms) == 1
        assert built.multiplier == pytest.approx(fit["ey0"].leverage.multiplier, rel=1e-6)
        factors = [arm.factor(0.0) for arm in fit["ate"].leverage.arms]
        bound += factors[0] > factors[1] and built.multiplier > factors[1] * (1.0 - 1e-6)
    assert bound > 0, "no draw binds the bound at the smaller factor"


def test_a_contrast_with_a_stored_natural_course_is_the_fitted_effect() -> None:
    """A fold-evaluated ``ey_obs`` stores its variance terms and no centring mass."""
    fit = _fit("folds")
    built = fit.contrast(lambda p: p[0] - p[1], ["ey_obs", "ey0"]).leverage
    fitted = fit["par"].leverage
    assert built.multiplier == pytest.approx(fitted.multiplier, rel=1e-6)
    assert built.cluster_df == pytest.approx(fitted.cluster_df, rel=1e-6)


def test_a_regime_that_treats_everyone_reads_the_treated_arm() -> None:
    """The pieces of a static regime are those of its arm, with weights, strata and a continuous
    outcome."""
    frame = _frame("continuous")
    options: dict[str, Any] = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "cross_fit": False,
        "simultaneous": False,
        "random_state": 0,
    }
    roles: dict[str, Any] = {"covariates": ["x", "s"], "strata": ["s"], "weights": "w", "id": "g"}
    arms = TMLE(estimands=("ey1", "ey0", "ate"), **options)
    static = TMLE(
        interventions=[Static(1, name="one"), Static(0, name="zero")], reference="zero", **options
    )
    arm_fit = arms.fit(frame, outcome="y", treatment="a", **roles).single()
    regime_fit = static.fit(frame, outcome="y", treatment="a", **roles).single()
    by_arm = _arm_leverage.arm_counts(
        arm_fit.repeats[0].nuisance, arm_fit.data, arm_fit.config, 0.0
    )
    counted = _arm_leverage.regime_counts(
        regime_fit.repeats[0].nuisance, regime_fit.data, regime_fit.config
    )
    assert by_arm is not None and counted is not None
    for regime, arm in (("ey_regime[one]", "ey1"), ("ate_regime[one vs zero]", "ate")):
        for stratum in ("", "[s=0]", "[s=1]"):
            name = regime if not stratum else f"{regime[:-1]}, s={stratum[3]}]"
            name = name if name in counted[0] else f"{regime}{stratum}"
            pieces, exact = counted[0][name].arms, by_arm[f"{arm}{stratum}"].arms
            for piece, held in zip(pieces, exact, strict=True):
                assert piece.gradient == held.gradient
                for part in ("mass", "share", "total", "centring"):
                    np.testing.assert_allclose(
                        getattr(piece.clusters, part), getattr(held.clusters, part), rtol=1e-8
                    )


def test_a_record_follows_its_curve_and_its_clusters() -> None:
    record = _fit()["ate"].leverage
    mapped = influence.scaled_leverage(record, -3.0, 9.0 * record.total_variance)
    assert [arm.gradient for arm in mapped.arms] == [-3.0 * arm.gradient for arm in record.arms]
    assert record.reference_floor == 1.0
    assert influence.replace(record, cluster_df=None).reference_floor == 5.0


def test_a_jackknife_variance_keeps_its_value_and_takes_the_degrees_of_freedom() -> None:
    plain, refit = _fit("crossfit"), _fit("jackknife")
    for name in ("ate", "ey1", "ey0", "att"):
        estimate = refit[name]
        assert estimate.jackknife is not None
        assert not estimate.leverage.scales_variance
        assert estimate.leverage.multiplier == 1.0
        assert estimate.variance == estimate.jackknife.jackknife_variance
        exact = dense([(1.0, Rows(plain, name))], corrected=False)
        assert estimate.leverage.cluster_df == pytest.approx(
            min(exact["d1"], exact["d2"]), rel=1e-8
        )
    built = refit.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"])
    assert built.leverage.multiplier == 1.0
    assert built.leverage.cluster_df == pytest.approx(refit["ate"].leverage.cluster_df, rel=1e-8)


def test_a_fold_evaluated_estimate_never_passes_its_pooled_count() -> None:
    fit = _fit("folds")
    for estimate in fit.estimates.values():
        assert estimate.effective_df <= fit.data.n_clusters - 4


def test_a_median_takes_the_largest_multiplier_and_the_smallest_df() -> None:
    fit = _fit("crossfit", repeats=3)
    counts = fit.estimator._correction_counts(fit)
    reference = fit.estimator._leverage_reference(fit.data, fit.estimates)
    for name, estimate in fit.estimates.items():
        records = [
            _arm_leverage._record(draw.estimates[name], [count[name]], None, reference)[0]
            for draw, count in zip(fit._repeats, counts, strict=True)
        ]
        assert len({record.cluster_df for record in records}) == 3
        assert name not in ("ate", "ey1", "atc") or len({r.multiplier for r in records}) == 3
        record = estimate.leverage
        assert record.multiplier == max(item.multiplier for item in records)
        assert record.cluster_df == min(item.cluster_df for item in records)


def test_the_covariance_carries_each_estimates_own_factor() -> None:
    fit = _fit("plain")
    names = ["ey1", "ey0", "att"]
    matrix = fit.covariance(names)
    for index, name in enumerate(names):
        assert matrix[index, index] == pytest.approx(fit[name].variance, rel=1e-12)


def test_a_truncation_row_at_the_fitted_bound_is_the_fit() -> None:
    for repeats in (1, 3):
        fit = _fit("crossfit", repeats=repeats)
        bound = fit.config.g_bounds[0]
        row = fit.diagnostics.truncation_curve([bound]).to_frame()
        row = row[row["estimand"] == "ate"].iloc[0]
        assert row["std_err"] == pytest.approx(fit["ate"].std_error, rel=1e-8)
        assert row["ci_lower"] == pytest.approx(fit["ate"].ci[0], rel=1e-8)


def test_zero_weight_clusters_and_a_weight_rescale_change_nothing() -> None:
    """A rescale of the weights, a relabelling, and two clusters of weight 0 against the fit
    without them."""
    frame = _frame("binary")
    silent = frame["g"].isin([4, 11])

    def fit(data: pd.DataFrame) -> Any:
        return (
            TMLE(
                outcome_learner=LogisticRegression(max_iter=1000, tol=1e-10),
                treatment_learner=LogisticRegression(max_iter=1000, tol=1e-10),
                cross_fit=False,
                simultaneous=False,
                estimands=("ate", "att"),
            )
            .fit(data, outcome="y", treatment="a", covariates=["x"], id="g", weights="w")
            .single()
        )

    plain = fit(frame)
    dropped = fit(frame[~silent])
    for changed, base in (
        (frame.assign(w=5.0 * frame["w"]), plain),
        (frame.assign(g=100 - frame["g"]), plain),
        (frame.assign(w=frame["w"].where(~silent, 0.0)), dropped),
    ):
        other = fit(changed)
        # The default truncation bound reads the row count, so zero-weight rows move it a little.
        rel = 1e-6 if base is plain else 5e-3
        for name in ("ate", "att"):
            assert other[name].leverage.multiplier == pytest.approx(
                base[name].leverage.multiplier, rel=rel
            )
            assert other[name].leverage.df == pytest.approx(base[name].leverage.df, rel=rel)
    assert abs(dropped["ate"].leverage.df / plain["ate"].leverage.df - 1.0) > 0.01


def test_the_fields_survive_a_round_trip() -> None:
    fit = _fit("plain")
    restored = loads(dumps(fit))
    for name, estimate in fit.estimates.items():
        other = restored[name]
        assert other.ci == estimate.ci
        assert other.leverage == estimate.leverage
        for arm, again in zip(estimate.leverage.arms, other.leverage.arms, strict=True):
            np.testing.assert_array_equal(arm.clusters.total, again.clusters.total)
    built = restored.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"])
    assert built.ci == fit.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"]).ci


def test_one_row_in_each_cluster_takes_the_clustered_rule() -> None:
    """The base variance is that of the same rows without ``id``. The factor is the level of the
    clustered form, below the factor of independent rows, which carries a second-order allowance
    that the clustered rule leaves to the degrees of freedom."""
    frame = _frame("binary").iloc[:120].copy()
    frame["row"] = np.arange(120)

    def fit(**roles: str) -> Any:
        return (
            TMLE(
                outcome_learner=LogisticRegression(max_iter=1000),
                treatment_learner=LogisticRegression(max_iter=1000),
                cross_fit=False,
                simultaneous=False,
                estimands=("ey1", "ate"),
            )
            .fit(frame, outcome="y", treatment="a", covariates=["x"], **roles)
            .single()
        )

    plain, single = fit(), fit(id="row")
    for name in ("ey1", "ate"):
        one, other = single[name], plain[name]
        assert one.leverage.total_variance == pytest.approx(other.leverage.total_variance)
        assert 1.0 < one.leverage.multiplier < other.leverage.multiplier
        assert one.leverage.cluster_df is not None and other.leverage.cluster_df is None
        assert one.effective_df == pytest.approx(one.leverage.df)
        assert math.isclose(one.std_error, other.std_error, rel_tol=0.1)


def test_an_unclustered_record_survives_a_round_trip() -> None:
    frame = _frame("binary")
    fit = (
        TMLE(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            simultaneous=False,
            estimands=("ate",),
        )
        .fit(frame, outcome="y", treatment="a", covariates=["x"])
        .single()
    )
    assert loads(dumps(fit))["ate"].leverage == fit["ate"].leverage


def _iptw(form: str, repeats: int, outcome: str = "binary") -> Any:
    names = ("ate", "ey1", "ey0", "rr", "or") if outcome == "binary" else ("ate", "ey1", "ey0")
    frame = _frame(outcome, outcome == "binary")
    if outcome != "binary":
        # A declared propensity that varies, so the tilt moves the mechanism and the regression.
        one = special.expit(-0.6 + 0.7 * frame["x"])
        frame = frame.assign(p1=one, p0=1.0 - one)
    return (
        AdaptiveIPTW(
            form=form,
            reduced_outcome_learner=LinearRegression(),
            cross_fit=repeats > 1,
            repeats=repeats,
            n_folds=3,
            random_state=0,
            estimands=names,
            simultaneous=False,
        )
        .fit(
            frame,
            outcome="y",
            treatment="a",
            covariates=["x"],
            treatment_probabilities={1: "p1", 0: "p0"},
            id="g",
        )
        .single()
    )


@pytest.mark.parametrize("form", ["targeted", "one_step"])
def test_an_inverse_weighted_mean_reads_its_own_residual_part(form: str) -> None:
    """Under a constant declared propensity the reduced regression of an arm is one constant, so
    the whole centred curve is the residual part ``I (Y - Q_r) / g`` and nothing is plug-in."""
    fit = _iptw(form, 1)
    for name in ("ey1", "ey0"):
        estimate = fit[name]
        [arm] = estimate.leverage.arms
        assert estimate.leverage.multiplier > 1.0
        cluster = np.asarray(fit.data.cluster)
        curve = cluster_terms(np.asarray(estimate.influence_curve), cluster).variance
        spread = np.zeros(fit.data.n)
        spread[np.unique(cluster, return_index=True)[1]] = arm.clusters.total
        np.testing.assert_allclose(cluster_terms(spread, cluster).variance, curve, atol=1e-8)
        assert estimate.leverage.multiplier == pytest.approx(arm.factor(0.0), rel=1e-8)


@pytest.mark.parametrize("form", ["targeted", "one_step"])
def test_the_residual_part_reads_the_reported_form(
    form: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An outcome on [0, 40] and a propensity that varies. The arm's total is the curve's total
    less that of ``Q_r - psi`` at the regression of the reported form. The other form's regression
    gives another total."""
    solved: list[Any] = []
    original = iptw._residual_parts

    def recorded(items: Any, which: str) -> Any:
        solved.extend(items)
        return original(items, which)

    monkeypatch.setattr(iptw, "_residual_parts", recorded)
    fit = _iptw(form, 1, "continuous")
    cluster = np.unique(np.asarray(fit.data.cluster), return_inverse=True)[1]
    # AdaptiveIPTW bounds no outcome, so its scale is the outcome's own.
    assert fit.repeats[0].nuisance.scaler.range == 1.0
    for code, name in ((1.0, "ey1"), (0.0, "ey0")):
        [item] = [entry for entry in solved if entry.spec.owner == code]
        [arm] = fit[name].leverage.arms
        first, last = item.regression_initial, item.regression
        own, other = (first, last) if form == "one_step" else (last, first)

        def rest(regression: np.ndarray, estimate: Any = fit[name]) -> np.ndarray:
            level = np.asarray(fit.repeats[0].nuisance.scaler.unscale_levels(regression))
            return np.bincount(
                cluster, weights=np.asarray(estimate.influence_curve) - level + level.mean()
            )

        def centred(totals: np.ndarray) -> np.ndarray:
            sizes = np.bincount(cluster) / cluster.size
            return totals - sizes * totals.sum()

        size = np.max(np.abs(arm.clusters.total))
        total = centred(arm.clusters.total)
        np.testing.assert_allclose(total, centred(rest(own)), atol=1e-8 * size)
        assert np.max(np.abs(total - centred(rest(other)))) > 1e-6 * size


@pytest.mark.parametrize("form", ["targeted", "one_step"])
@pytest.mark.parametrize("repeats", [1, 3])
def test_a_contrast_of_inverse_weighted_means_is_the_fitted_one(form: str, repeats: int) -> None:
    fit = _iptw(form, repeats)
    difference = fit.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"])
    ratio = fit.ratio("ey1", "ey0")
    for built, name in ((difference, "ate"), (ratio, "rr")):
        assert built.leverage.multiplier > 1.0
        assert built.leverage.multiplier == pytest.approx(fit[name].leverage.multiplier, rel=1e-6)
        assert built.leverage.df == pytest.approx(fit[name].leverage.df, rel=1e-6)
        assert built.ci == pytest.approx(fit[name].ci, rel=1e-6)


def test_totals_that_were_not_read_give_a_contrast_the_factor_of_the_fit() -> None:
    fit = _fit("plain", by_cluster=True)
    cluster = np.unique(np.asarray(fit.data.cluster), return_inverse=True)[1]

    def unread(name: str) -> Any:
        estimate = fit[name]
        arms = tuple(
            influence.replace(
                arm,
                clusters=influence.replace(arm.clusters, total=np.full(24, np.nan)),
            )
            for arm in estimate.leverage.arms
        )
        return influence.replace(estimate, leverage=influence.replace(estimate.leverage, arms=arms))

    fitted = influence.clustered_leverage(
        fit["ate"], unread("ate").leverage, cluster, fit["ate"].centring
    )
    built = influence.shared_leverage([unread("ey1"), unread("ey0")], [1.0, -1.0], cluster=cluster)
    assert fitted.multiplier == max(arm.factor(0.0) for arm in fitted.arms) > 1.0
    assert built.multiplier == pytest.approx(fitted.multiplier, rel=1e-10)
    assert built.df == pytest.approx(fitted.df, rel=1e-10)
    fewest = min(deciding_clusters_df(arm.clusters.share) for arm in fitted.arms)
    assert fitted.cluster_df == pytest.approx(fewest, rel=1e-10)


def test_each_term_of_the_degrees_of_freedom_binds_somewhere() -> None:
    """The arm's row count, ``d_1`` and ``d_2``, each the smallest in some design."""
    record = _fit("plain")["ey1"].leverage
    binding = set()
    for fit in (_fit("plain"), _fit("plain", by_cluster=True), _fit("weighted"), _rows_bind()):
        for estimate in fit.estimates.values():
            record = estimate.leverage
            rows = Rows(fit, estimate.name)
            exact = dense([(1.0, rows)])
            terms = {
                "rows": record.label_count - 1.0,
                "d1": exact["d1"],
                "d2": exact["d2"],
            }
            name = min(terms, key=terms.__getitem__)
            assert record.df == pytest.approx(max(terms[name], 1.0), rel=1e-7)
            binding.add(name)
    assert binding == {"rows", "d1", "d2"}


@functools.cache
def _rows_bind() -> Any:
    """Sixty clusters of three, one treated row in each of twelve: the arm has twelve rows."""
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(60), 3)
    x = rng.normal(size=g.size)
    a = np.zeros(g.size, int)
    a[np.arange(0, 36, 3)] = 1
    y = rng.binomial(1, 0.3 + 0.3 * a)
    y[[0, 3]] = [0, 1]
    frame = pd.DataFrame({"y": y, "a": a, "x": x, "g": g})
    return (
        TMLE(
            outcome_learner=LogisticRegression(C=1e-4),
            treatment_learner=LogisticRegression(C=1e-4),
            cross_fit=False,
            simultaneous=False,
            estimands=("ey1", "ate"),
        )
        .fit(frame, outcome="y", treatment="a", covariates=["x"], id="g")
        .single()
    )


def test_the_deciding_df_of_a_log_ratio_reads_the_slopes() -> None:
    """A treated mean near 0.05 against 0.3: on the log scale the treated arm counts 36 times as
    much as on the difference, so its few clusters decide the ratio. The mutation reads the arms at
    slopes of 1."""
    rng = np.random.default_rng(6)
    g = np.repeat(np.arange(30), 40)
    a = (g < 6).astype(int)
    y = rng.binomial(1, np.where(a == 1, 0.05, 0.3))
    frame = pd.DataFrame({"y": y, "a": a, "x": rng.normal(size=g.size), "g": g})
    fit = (
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(C=1e-4),
            cross_fit=False,
            simultaneous=False,
            estimands=("ate", "rr", "ey1", "ey0"),
        )
        .fit(frame, outcome="y", treatment="a", covariates=["x"], id="g")
        .single()
    )
    exact = dense([(1.0, Rows(fit, "rr"))])
    record = fit["rr"].leverage
    _agrees(record, exact)
    slopes = [arm.gradient for arm in record.arms]
    assert slopes == pytest.approx([1.0 / fit["ey1"].psi, -1.0 / fit["ey0"].psi], rel=1e-8)
    flat = dense([(1.0, Rows(fit, "ate"))])
    assert exact["d2"] < 6.0
    assert abs(flat["d2"] / exact["d2"] - 1.0) > 0.2


def test_a_difference_of_a_stratum_and_the_whole_is_bounded() -> None:
    """Treatment by cluster, one stratum against every row: the inputs share the stratum's rows."""
    frame = _frame("binary", True)
    fit = (
        TMLE(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            simultaneous=False,
            estimands=("ate",),
        )
        .fit(frame, outcome="y", treatment="a", covariates=["x", "s"], id="g", strata=["s"])
        .single()
    )
    exact = dense([(1.0, Rows(fit, "ate[s=0]")), (-1.0, Rows(fit, "ate"))])
    built = fit.contrast(lambda p: p[0] - p[1], ["ate[s=0]", "ate"])
    _agrees(built.leverage, exact)
    assert exact["unbounded"] > 1.0
    assert built.leverage.multiplier <= exact["largest"] * (1.0 + 1e-10)


def test_a_contrast_with_the_natural_course_is_the_dense_one() -> None:
    """``ey1 - ey_obs`` as ``-(PAR of the treated arm)``: the treated arm's residual, and the
    outcome's mean in the plug-in part."""
    frame = _frame("binary", True)
    swapped = frame.assign(a=1 - frame["a"])

    def fit(data: pd.DataFrame, names: tuple[str, ...]) -> Any:
        return (
            TMLE(
                outcome_learner=LogisticRegression(max_iter=1000, tol=1e-10),
                treatment_learner=LogisticRegression(max_iter=1000, tol=1e-10),
                cross_fit=False,
                simultaneous=False,
                estimands=names,
            )
            .fit(data, outcome="y", treatment="a", covariates=["x"], id="g")
            .single()
        )

    built = fit(frame, ("ey1", "ey_obs")).contrast(lambda p: p[0] - p[1], ["ey1", "ey_obs"])
    exact = dense([(1.0, Rows(fit(swapped, ("par",)), "par"))])
    assert built.leverage.multiplier == pytest.approx(exact["multiplier"], rel=1e-5)
    assert built.leverage.cluster_df == pytest.approx(min(exact["d1"], exact["d2"]), rel=1e-5)


def _varied(**options: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    settings = {
        "outcome_learner": LogisticRegression(max_iter=1000),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "cross_fit": False,
        "simultaneous": False,
        **options,
    }
    return _frame("binary").copy(), settings


def test_a_three_arm_contrast_is_the_fitted_one() -> None:
    frame, settings = _varied(estimands=("ate", "ey"))
    rng = np.random.default_rng(8)
    frame["a"] = frame["a"] + rng.binomial(1, 0.5, len(frame)) * (frame["a"] == 1)
    fit = TMLE(**settings).fit(frame, outcome="y", treatment="a", covariates=["x"], id="g").single()
    means = [name for name in fit.estimates if name.startswith("ey")]
    effects = [name for name in fit.estimates if name.startswith("ate")]
    assert (len(means), len(effects)) == (3, 2)
    for index, name in enumerate(effects, start=1):
        built = fit.contrast(lambda p: p[0] - p[1], [means[index], means[0]])
        assert built.psi == pytest.approx(fit[name].psi)
        assert built.leverage.multiplier == pytest.approx(fit[name].leverage.multiplier, rel=1e-8)
        assert built.leverage.df == pytest.approx(fit[name].leverage.df, rel=1e-8)
    average = fit.contrast(lambda p: p[0] - (p[1] + p[2]) / 2.0, means)
    assert len(average.leverage.arms) == 3
    assert 1.0 <= average.leverage.multiplier <= max(a.factor(0.0) for a in average.leverage.arms)


def test_missing_outcomes_keep_the_scale_of_each_arm() -> None:
    """With outcomes missing the fraction reads the natural-course mean of its own fluctuation.
    ``-1 / E[Y]`` is its slope, and a ratio built from ``ey0`` and ``ey_obs`` is the same one."""
    frame, settings = _varied(estimands=("ey0", "ey_obs", "paf", "par"))
    rng = np.random.default_rng(4)
    frame["y"] = frame["y"].astype(float).where(rng.random(len(frame)) > 0.2)
    frame["seen"] = frame["y"].notna().astype(int)
    settings["missingness_learner"] = LogisticRegression(max_iter=1000)
    fit = (
        TMLE(**settings)
        .fit(frame, outcome="y", treatment="a", covariates=["x"], id="g", delta="seen")
        .single()
    )
    [arm] = fit["paf"].leverage.arms
    assert arm.gradient == pytest.approx(-1.0 / fit["ey_obs"].psi, rel=1e-8)
    built = fit.contrast(lambda p: 1.0 - p[0] / p[1], ["ey0", "ey_obs"])
    assert built.leverage.multiplier == pytest.approx(fit["paf"].leverage.multiplier, rel=1e-6)
    assert built.leverage.df == pytest.approx(fit["paf"].leverage.df, rel=1e-6)


def test_the_bounds_at_zero_strength_are_the_reported_limits() -> None:
    """The omitted-variable limits and the marginal bounds of a clustered fit read the factor and
    the degrees of freedom its interval reads."""
    fit = _fit("plain")
    estimate = fit["ate"]
    record = estimate.leverage
    assert record.multiplier > 1.0 and record.df < estimate.reference_df
    limits = omitted_variable_bounds(fit, "ate", cf_y=0.0, cf_d=0.0, rho=1.0)
    half = stats.t.ppf(0.95, estimate.effective_df) * estimate.std_error
    assert limits.ci_lower == pytest.approx(estimate.psi - half, rel=1e-8)
    assert limits.ci_upper == pytest.approx(estimate.psi + half, rel=1e-8)
    bound = marginal._leveraged_df(estimate.reference_df, record, True)
    assert bound == estimate.effective_df


def test_an_e_value_limit_reads_the_reported_interval() -> None:
    fit = _fit("plain")
    ratio = fit["rr"]
    limit = ratio.ci[0] if ratio.psi > 1.0 else 1.0 / ratio.ci[1]
    expected = 1.0 if limit <= 1.0 else limit + math.sqrt(limit * (limit - 1.0))
    assert fit.sensitivity.evalue("rr").limit == pytest.approx(expected, rel=1e-8)


def test_a_band_takes_the_factor_once() -> None:
    """At 40 clusters or more a clustered fit has a band. Each half-width carries the estimate's own
    factor once, and the critical value is that of the curves without the factor: dropping the
    records moves the half-widths by the factors alone."""
    frame = pd.concat([_frame("binary"), _frame("binary", seed=5).assign(g=lambda d: d["g"] + 24)])
    _, settings = _varied(estimands=("ate", "ey1", "ey0"), simultaneous=True)
    fit = TMLE(**settings).fit(frame, outcome="y", treatment="a", covariates=["x"], id="g").single()
    assert fit.data.n_clusters == 48
    band = fit.simultaneous
    assert band is not None
    for name in ("ey1", "ey0"):
        estimate, (low, high) = fit[name], band.bands[name]
        half = (special.logit(high) - special.logit(low)) / 2.0
        spread = estimate.std_error / (estimate.psi * (1.0 - estimate.psi))
        assert band.scales[name] == "logit"
        assert half == pytest.approx(band.critical_value * spread, rel=1e-8)
        assert estimate.std_error**2 == pytest.approx(
            estimate.leverage.total_variance * estimate.leverage.multiplier, rel=1e-10
        )
    assert fit["ey1"].leverage.multiplier > 1.0
    bare = {
        name: influence.without_leverage(estimate)[0] for name, estimate in fit.estimates.items()
    }
    plain = simultaneous_bands(bare, random_state=0, cluster=fit.data.cluster)
    corrected = simultaneous_bands(fit.estimates, random_state=0, cluster=fit.data.cluster)
    assert corrected.critical_value == pytest.approx(plain.critical_value, rel=1e-10)
