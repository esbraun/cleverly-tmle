"""Guard selection for complete arm means with flexible reduced regressions."""

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from sklearn.tree import DecisionTreeRegressor

from cleverly import _support as support
from cleverly.data import CausalData
from cleverly.estimators import DRTMLE
from cleverly.exceptions import CapabilityError, DataError
from tests.studies import canonical_known_mechanism_drtmle as known
from tests.studies.canonical_drtmle import ColumnLogistic
from tests.studies.drtmle_one_wrong import CubicLeastSquares, CubicLogistic

SLOTS = (
    "reduced_outcome_learner",
    "reduced_treatment_learner",
    "reduced_mechanism_residual_learner",
)
BOTH = ("Q", "g")
PROBS = {0: "p0", 1: "p1"}


def frame(trial=False):
    n = 500 if trial else 1000
    rng = np.random.default_rng([361777, 0, n] if trial else [50100, n])
    v, w = rng.normal(size=(2, n))
    if trial:
        rng.normal(size=n)
    p = 0.5 if trial else expit(0.6 * v - 0.4 * w)
    a = (rng.random(n) < p) * 1.0
    y = (
        rng.random(n) < expit(0.5 * v + 0.5 * w + 0.75 * v * w + a * (0.5 + 0.5 * v + 0.25 * w))
    ) * 1.0
    return pd.DataFrame({"A": a, "Y": y, "V": v, "W": w, "p0": 1 - p, "p1": p})


def data(declared=True, f=None, **kw):
    return CausalData.from_frame(
        frame() if f is None else f,
        outcome="Y",
        treatment="A",
        covariates=["V", "W"],
        treatment_probabilities=PROBS if declared else None,
        **kw,
    )


def logit():
    return LogisticRegression(C=np.inf, max_iter=2000)


def estimator(**kw):
    settings = {
        "outcome_learner": logit(),
        "treatment_learner": logit(),
        "cross_fit": False,
        "random_state": 0,
        "simultaneous": False,
        "estimands": ("ey0", "ey1", "ate"),
        "reduced_outcome_learner": make_pipeline(
            SplineTransformer(n_knots=101, degree=0, knots="quantile", extrapolation="continue"),
            LinearRegression(fit_intercept=False),
        ),
        "reduced_treatment_learner": CubicLogistic(),
        "reduced_mechanism_residual_learner": CubicLeastSquares(),
    }
    return DRTMLE(**(settings | kw))


@pytest.mark.parametrize("declared", [False, True])
def test_spline(declared):
    d = data(declared)
    with pytest.warns(UserWarning, match="Flexible reduced regressions"):
        r = estimator().fit(d).single()
    e = r.estimates["ate"]
    assert r.extra["drtmle"].guard_in_force == (() if declared else BOTH)
    assert e.support.label == ("supported" if declared else "experimental")
    assert e.support.row == ("D06.none" if declared else "D07.estimated_g")
    expected = (
        (0.05353263055081359, -0.00769029582191557, 0.1141525921891483)
        if declared
        else (0.07411034433697078, 0.015530353978908604, 0.13196423674954746)
    )
    np.testing.assert_allclose((e.psi, *e.ci), expected, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("cf", [True, False])
@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("request_kind", ["bare", "ate", "three"])
def test_defaults(cf, declared, request_kind):
    s = DRTMLE(cross_fit=cf, **({"estimands": ("ate",)} if request_kind == "ate" else {}))
    d = data(declared)
    if request_kind == "bare":
        with pytest.raises(CapabilityError, match=r"att.*atc"):
            s.fit(d)
        return
    if request_kind == "three":
        d = CausalData.from_frame(
            known.law.sample(2000, 36100, arms=3),
            outcome="Y",
            treatment="A",
            covariates=known.COVARIATES,
            treatment_probabilities=known.PROBABILITIES[3] if declared else None,
        )
    names = s._resolve_estimands_for_data(d).estimands
    item = support.support_for(support.classify(s, d, names), "influence_curve", estimand="ate")
    assert s.guard_in_force(d) == (() if declared and not cf else BOTH)
    assert item.label == ("supported" if cf and not declared else "experimental")
    if cf and not declared:
        assert item.row == ("D11" if request_kind == "ate" else "D12")
    if not cf and request_kind == "ate":
        assert item.row == ("D06.none" if declared else "D07.estimated_g")
    assert bool(s._arm_decision(d).notice) == (not cf)


class Pieces(BaseEstimator):
    cleverly_learner_family = "donsker"

    def __init__(self, k):
        self.k = k

    def cleverly_design_columns(self, columns):
        return self.k - 1

    def group(self, x):
        return np.searchsorted(self.edges, np.asarray(x).ravel(), side="right")

    def fit(self, X, y, sample_weight=None):
        self.edges = np.quantile(np.asarray(X).ravel(), np.arange(1, self.k) / self.k)
        i = self.group(X)
        w = np.ones(len(i)) if sample_weight is None else np.asarray(sample_weight).ravel()
        n = np.bincount(i, w, minlength=self.k)
        s = np.bincount(i, w * np.asarray(y).ravel(), minlength=self.k)
        self.means = np.divide(s, n, out=np.zeros_like(s), where=n > 0)
        self.classes_ = np.array([0.0, 1.0])
        return self


class Means(RegressorMixin, Pieces):
    cleverly_learner_family = "donsker"
    cleverly_design_columns = Pieces.cleverly_design_columns

    def predict(self, X):
        return self.means[self.group(X)]


class Shares(ClassifierMixin, Pieces):
    cleverly_learner_family = "donsker"
    cleverly_design_columns = Pieces.cleverly_design_columns

    def predict_proba(self, X):
        p = self.means[self.group(X)]
        return np.column_stack([1 - p, p])


@pytest.mark.parametrize("slot", range(3))
@pytest.mark.parametrize("pieces", [4, 5])
@pytest.mark.parametrize("declared", [False, True])
def test_dimension(slot, pieces, declared):
    helpers = [CubicLeastSquares(), CubicLogistic(), CubicLeastSquares()]
    helpers[slot] = (Means, Shares, Means)[slot](pieces)
    s = estimator(**dict(zip(SLOTS, helpers, strict=True)))
    d = data(declared)
    decision = s._arm_decision(d)
    assert decision.readings[slot] == (("qr", "gr1", "gr2")[slot], pieces, pieces == 4)
    assert decision.effective == (() if pieces == 5 and declared else BOTH)
    r = s.fit(d).single()
    assert (r.nuisance.reduced is None) == decision.fallback
    assert r.solved_corrections == bool(decision.effective)
    if pieces == 4:
        from cleverly.estimators.tmle import correction_parts

        step = r.fluctuations["mean"]
        parts = correction_parts(
            d, r.nuisance, step, step.targeted, r.nuisance.scaler.scale(d.outcome)
        )
        assert max(np.max(np.abs(x)) for x in parts.d_g.values()) > 1e-6
    if pieces == 5 and not declared:
        assert r.estimates["ate"].support.label == "experimental"


def test_all_slots_trial():
    s = estimator(
        estimands=("ate",), **dict(zip(SLOTS, (Means(20), Shares(20), Means(20)), strict=True))
    )
    r = s.fit(data(False, frame(True))).single()
    assert r.estimates["ate"].support.label == "experimental"
    assert r.estimates["ate"].psi == pytest.approx(0.06742385501008019, abs=1e-12, rel=1e-10)


def test_primary_width():
    from cleverly._design_width import design_columns

    for z, w in [
        (ColumnLogistic(), 6),
        (ColumnLogistic([0, 1]), 2),
        (CubicLeastSquares(), 3),
        (CubicLogistic(), 3),
    ]:
        width = design_columns(z, 6, 0, indicators=False)
        assert not width.lower_bound and width.total == w


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-12, rtol=1e-10)


def paired(r, other):
    assert r.estimates.keys() == other.estimates.keys()
    close(r.covariance(), other.covariance())
    for name, e in r.estimates.items():
        b = other.estimates[name]
        assert e.inference == b.inference
        close((e.psi, e.plugin_std_error), (b.psi, b.plugin_std_error))
        close(e.influence_curve, b.influence_curve)
        if e.inference == "influence_curve":
            close(e.ci, b.ci)
    for arm, q in r.nuisance.outcome.arms.items():
        close(q, other.nuisance.outcome.arms[arm])
    for draw, ref in zip(r.repeats, other.repeats, strict=True):
        for key, step in draw.fluctuations.items():
            for arm, q in step.targeted.arms.items():
                close(q, ref.fluctuations[key].targeted.arms[arm])


def test_exact():
    from cleverly import ATE, CausalStudy, DRTMLEMethod, PointTreatment
    from tests.unit import _known_mechanism_support as law

    f = law.point_frame()
    roles = {"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2"]}
    matrix = law.mechanism(f)
    for form in ({1: "p1", 0: "p0"}, {1: matrix[:, 1], 0: matrix[:, 0]}, matrix, matrix[:, 1]):
        r = estimator().fit(f, **roles, treatment_probabilities=form).single()
        assert abs(r.estimates["ate"].psi - 0.275) < 1e-9
        curves = []
        for arm in (0, 1):
            q = r.fluctuations["mean"].targeted.arms[arm]
            h = (f.A.to_numpy() == arm) / matrix[:, arm]
            residual = f.Y.to_numpy() - q
            assert np.max(abs(h * residual)) > 0.1
            u = q + h * residual
            curves.append(u - q.mean())
            close(curves[-1], r.estimates[f"ey{arm}"].influence_curve)
        assert not np.array_equal(matrix[:, 0], matrix[:, 1])
        close(curves[1] - curves[0], r.estimates["ate"].influence_curve)
        reported = r.covariance(("ey0", "ey1"))
        assert abs(reported[0, 1]) > 1e-10
        cov = np.cov(curves)
        assert abs(cov[0, 1]) > 1e-4
        close(
            np.var(r.estimates["ate"].influence_curve, ddof=1),
            cov[0, 0] + cov[1, 1] - 2 * cov[0, 1],
        )
    d = CausalData.from_frame(f, **roles, treatment_probabilities=PROBS)
    paired(estimator().fit(d).single(), r)
    wrong = estimator().fit(f, **roles, treatment_probabilities=np.full(len(f), 0.5)).single()
    assert abs(wrong.estimates["ate"].psi - 0.275) > 1e-4
    study = CausalStudy(
        f,
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W1", "W2"), treatment_probabilities=PROBS
        ),
    )
    result = study.identify(ATE()).estimate(
        DRTMLEMethod(
            reduced_outcome_learner=DecisionTreeRegressor(),
            reduced_mechanism_residual_learner=LinearRegression(),
            reduced_treatment_learner=logit(),
        ).with_overrides(cross_fit=False, outcome_learner=logit())
    )
    assert abs(result.estimates["ate"].psi - 0.275) < 1e-9
    for scale in (1, 17):
        f["weight"] = scale * f.wt
        weighted = (
            estimator()
            .fit(
                f, **roles, treatment_probabilities=PROBS, weights="weight", mechanism_law="target"
            )
            .single()
        )
        assert abs(weighted.estimates["ate"].psi - law.point_truth(weighted=True)["ate"]) < 1e-9


@pytest.mark.parametrize("guard", [("Q",), ("g",), BOTH, BOTH[::-1], ()])
def test_diagnostics(guard):
    class Throw(DecisionTreeRegressor):
        def fit(self, *args, **kwargs):
            raise AssertionError("trained a skipped reduction")

    s = estimator(guard=guard, reduced_outcome_learner=Throw())
    r = s.fit(data()).single()
    assert not r.solved_corrections and r.nuisance.reduced is r.nuisance.inner is None
    assert bool(r.nuisance.arm_decision.notice) == bool(guard)
    assert r.estimates["ate"].support.label == ("supported" if guard else "experimental")
    paired(r, estimator(guard=()).fit(data()).single())


@pytest.mark.parametrize(
    "cf,mode", [(False, "pooled"), (False, "foldwise"), (True, "pooled"), (True, "foldwise")]
)
@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("reduction", ["univariate", "bivariate"])
@pytest.mark.parametrize("order", ["benkeser", "drtmle"])
def test_splits(cf, mode, declared, reduction, order):
    from cleverly.estimators import drtmle

    d = data(declared)
    s = estimator(
        cross_fit=cf,
        reduced_crossfit=mode,
        reduction=reduction,
        update_order=order,
        reduced_treatment_learner=logit(),
        reduced_outcome_learner=DecisionTreeRegressor(min_samples_leaf=40),
        n_folds=5,
        repeats=2 if cf else 1,
    )
    isolated = cf and mode == "foldwise"
    if isolated:
        from unittest.mock import patch

        with patch.object(drtmle, "_read_reduction", side_effect=AssertionError):
            assert s._arm_decision(d).scope == "foldwise"
    r = s.fit(d).single()
    for draw in r.repeats:
        assert (draw.nuisance.inner is not None) == isolated
        assert (draw.nuisance.reduced is not None) == (isolated or not declared)
        assert draw.nuisance.arm_decision == r.extra["drtmle"].arm_decision
    if declared and not isolated:
        s.guard = ()
        paired(r, s.fit(d).single())


def test_reader():
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.linear_model import LassoCV, Ridge
    from sklearn.preprocessing import PolynomialFeatures

    from cleverly.estimators.drtmle import _read_reduction
    from cleverly.learners import GLM, SuperLearner

    for z in (
        Ridge(),
        LassoCV(),
        DummyClassifier(),
        DummyRegressor(),
        GLM(),
        make_pipeline(PolynomialFeatures(3, include_bias=False), Ridge()),
    ):
        assert _read_reduction(z, 1)[1]
    for z in (
        None,
        (Ridge(),),
        SuperLearner([Ridge()]),
        make_pipeline(PolynomialFeatures(4), Ridge()),
    ):
        assert not _read_reduction(z, 1)[1]

    class Inherited(Means):
        pass

    assert not _read_reduction(Inherited(3), 1)[1]
    for marker in ("parametric", "donsker"):

        class Declared(Means):
            cleverly_learner_family = marker

            def cleverly_design_columns(self, p):
                return self.k if p == 2 else 0

        for k in (True, 1.0, np.int64(1), None, -1, 4, 3):
            pipe = make_pipeline(PolynomialFeatures(2, include_bias=False), Declared(k))
            assert _read_reduction(pipe, 1)[1] == (k == 3)
    s = estimator(
        reduced_outcome_learner=LinearRegression(),
        reduced_mechanism_residual_learner=None,
        outcome_learner=Means(5),
    )
    assert not s.guard_in_force(data())
    s.reduction = "bivariate"
    assert s.guard_in_force(data()) == BOTH
    s.reduced_treatment_learner = make_pipeline(PolynomialFeatures(2, include_bias=False), logit())
    assert not s.guard_in_force(data())


def test_registered():
    from tests.studies import drtmle_foldwise as fits
    from tests.studies import drtmle_foldwise_properties as props

    group = props.GROUPS["spline_qr"]
    f, _ = props._draw((("spline_qr", 0, 0),))
    with warnings.catch_warnings(record=True) as records:
        r = fits.fit_cleverly(f, group.scenario, group.fits[0][3])
    assert not any("Flexible reduced" in str(w.message) for w in records)
    assert r.nuisance.inner and r.nuisance.reduced
    e = r.estimates["ate"]
    assert (e.support.label, e.support.row) == ("supported", "D11")
    close((e.psi, *e.ci), (0.05279253527978134, 0.016055729389183267, 0.08931508516807597))


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("keep", [True, False])
def test_replay(declared, keep):
    from cleverly.estimators.serialize import dumps, loads
    from cleverly.sensitivity import truncation_curve
    from cleverly.validation import correction_check

    d = data(declared)
    s = estimator(
        keep_learners=keep,
        estimands=("ate", "ey0", "ey1", "ey_obs", "par", "paf", "rr", "or"),
        simultaneous=True,
        n_bootstrap=4,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = s.fit(d).single()
    notice = "Flexible reduced regressions (qr). " + (
        "Requested guard=('Q', 'g'), effective guard=(). Ordinary TMLE uses the declared treatment probabilities. Its interval requires a correct declaration and the usual inference conditions."
        if declared
        else "Requested and effective guard=('Q', 'g'). The guarded estimate is experimental. Its interval, when shown, may be too short."
    )
    assert [str(x.message) for x in w if "Flexible reduced" in str(x.message)] == [notice]
    import html

    from cleverly.validation._fit_record import point_settings

    record = r.extra["drtmle"]
    assert record.describe() == notice
    assert point_settings(r).count(notice) == 1
    for obj in (record, r):
        assert notice in " ".join(str(obj.summary()).split())
        assert notice in html.unescape(obj._repr_html_())
    if not declared:
        assert r["ate"].support.reason.count(notice) == 1
    loaded = loads(dumps(r))
    assert (loaded.fitted_learners is not None) == keep
    assert loaded.nuisance.arm_decision == r.nuisance.arm_decision
    assert bool(correction_check(r, tolerance=1e-4).rows) != declared
    paired(loaded, r)
    paired(loaded.estimator.refit(loaded.data), r)
    if not declared:
        assert all(e.support.label == "experimental" for e in r.estimates.values())
    else:
        paired(r, estimator(estimands=s.estimands, guard=()).fit(d).single())
    e = s.retarget(d, r.nuisance, estimands=("ate",))[0]["ate"]
    close(e.psi, r.estimates["ate"].psi)
    if declared:
        with pytest.raises(CapabilityError, match="126"):
            s.retarget(d, r.nuisance, estimands=("ate",), g_bounds=(0.25, 0.75))
    for changed in (
        replace(r.nuisance, arm_decision=None),
        replace(r.nuisance, reduced=object() if declared else None),
        replace(r.nuisance, inner=object()),
    ):
        with pytest.raises(DataError, match="cached DR-TMLE"):
            s.retarget(d, changed, estimands=("ate",))
    with pytest.raises(DataError, match="cached DR-TMLE"):
        s.retarget(data(not declared), r.nuisance, estimands=("ate",))
    if declared:
        f = frame()
        f["p1"] = f["p0"] = 0.5
        with pytest.raises(DataError, match="cached DR-TMLE"):
            s.retarget(data(f=f), r.nuisance, estimands=("ate",))
    s.reduced_outcome_learner = LinearRegression()
    with pytest.raises(DataError, match="cached DR-TMLE"):
        s.retarget(d, r.nuisance, estimands=("ate",))
    r.estimator.reduced_outcome_learner = LinearRegression()
    with pytest.raises(DataError, match="cached DR-TMLE"):
        truncation_curve(r, bounds=[(0.01, 0.99)])


@pytest.mark.parametrize("declared", [False, True])
def test_refuters(declared):
    from cleverly.validation import refute

    r = estimator(estimands=("ate",), evaluation=data(declared)).fit(data(declared)).single()
    assert bool(r.nuisance.companion.reduced) != declared
    for test in ("random_common_cause", "placebo", "subset"):
        report = refute(r, tests=[test], n_replicates=3, random_state=361)
        assert report.tests[0].n_failed == 0
        assert report.tests[0].n_replicates == 3
        assert any("Flexible reduced" in item.message for item in report.refit_warnings)


@pytest.mark.parametrize("clusters", [9, 10, 14, 15])
@pytest.mark.parametrize("cf", [True, False])
def test_floor(clusters, cf):
    f = frame()
    f["id"] = np.arange(len(f)) % clusters
    d = data(f=f, id="id")
    kw = {"cross_fit": cf, "n_folds": 5, "reduced_crossfit": "pooled"}
    a = estimator(**kw).fit(d).single()
    paired(a, estimator(**kw, guard=()).fit(d).single())
    assert (
        support.point_interval_floor(a.estimator, d)
        == support.interval_floor(a.config.support_key)
        == 10
    )
    assert a.estimates["ate"].inference == (
        "few_cluster_plugin" if clusters == 9 else "influence_curve"
    )


@pytest.mark.parametrize("strata", [True, False])
def test_weights(strata):
    f = frame()
    f["site"] = (f.V > 0) * 1.0
    f["weight"] = (np.arange(len(f)) % 4 != 0) * 1.0

    def prepare(**kw):
        return CausalData.from_frame(
            f,
            outcome="Y",
            treatment="A",
            covariates=["V", "W", "site"],
            strata=["site"] if strata else None,
            weights="weight",
            treatment_probabilities=PROBS,
            mechanism_law=kw.pop("mechanism_law", "target"),
            **kw,
        )

    d = prepare(weights_estimated=True)
    for scale in (1, 17):
        f.weight *= scale
        r = estimator().fit(prepare(weights_estimated=True)).single()
        paired(r, estimator(guard=()).fit(d).single())
        assert np.all(r.estimates["ate"].influence_curve[f.weight == 0] == 0)
    with pytest.raises(CapabilityError):
        estimator().fit(prepare(mechanism_law="sample"))
    f.loc[(f.A == 1) & ((f.site == 1) if strata else True), "weight"] = 0.0
    from cleverly.estimators.serialize import dumps, loads

    lost = prepare()
    cached = loads(dumps(r))
    for run in (
        lambda: estimator().fit(lost),
        lambda: estimator()._bootstrap_point_estimates(lost, None, ("ate",)),
        lambda: cached.estimator.retarget(lost, cached.nuisance, estimands=("ate",)),
        lambda: cached.estimator.refit(lost),
    ):
        where = "baseline stratum" if strata else "the sample"
        with pytest.raises(DataError, match=f"treatment arm 1 in {where}"):
            run()


@pytest.mark.parametrize("declared", [False, True])
def test_exclusions(declared):
    s = estimator(estimands=("ey_obs",))
    r = s.fit(data(declared)).single()
    assert r.nuisance.arm_decision.scope == "observed"
    assert r.solved_corrections
    with pytest.raises(DataError, match="cached DR-TMLE"):
        s.retarget(r.data, r.nuisance, estimands=("ate",))
    f = frame()
    f["delta"] = (np.arange(len(f)) % 4 != 0) * 1.0
    f.loc[f.delta == 0, "Y"] = np.nan
    d = data(declared, f, delta="delta")
    r = estimator(missingness_learner=logit(), max_outer=2).fit(d).single()
    assert r.solved_corrections and r.nuisance.arm_decision is None
    with pytest.raises(CapabilityError):
        estimator(cross_fit=True).fit(d)


def test_replicates():
    from tests.unit.test_replicate_weights import _brr_frame, _data

    f, design = _brr_frame()
    for declared in (True, False):
        d = _data(
            f,
            replicates=design,
            **(
                {"treatment_probabilities": np.full(len(f), 0.5), "mechanism_law": "target"}
                if declared
                else {}
            ),
        )
        e = estimator().fit(d).single().estimates["ate"]
        if declared:
            assert e.reference_df == 16
        else:
            assert e.inference == "reduced_regression_plugin"


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("n", [5, 10])
def test_supplied(declared, n):
    from cleverly import SplitPlan

    d = data(declared)
    from cleverly.learners import random_partition

    plan = SplitPlan.from_folds([random_partition(d.n, n, seed=0)])
    s = estimator(cross_fit=True, split_plan=plan, n_folds=n, reduced_outcome_learner=Means(5))
    r = s.fit(d).single()
    assert r.nuisance.inner is not None
    assert r.extra["drtmle"].guard_in_force == BOTH
    s.reduced_crossfit = "pooled"
    with pytest.raises(DataError, match="cached DR-TMLE"):
        s.retarget(d, r.nuisance, estimands=("ate",))
    pooled = s.fit(d).single()
    assert pooled.solved_corrections != declared
    s.reduced_crossfit = "foldwise"
    with pytest.raises(DataError, match="cached DR-TMLE"):
        s.retarget(d, pooled.nuisance, estimands=("ate",))


def test_residual_and_refusals():
    s = estimator()
    s.reduced_mechanism_residual_learner = s.reduced_outcome_learner
    s.reduced_outcome_learner = CubicLeastSquares()
    paired(s.fit(data()).single(), estimator(guard=()).fit(data()).single())
    for name in ("reduced_mechanism_residual_learner", "reduced_outcome_learner"):
        with pytest.raises(CapabilityError, match="classifier"):
            estimator(**{name: None}).fit(data())
    with pytest.raises(CapabilityError):
        estimator(cross_fit=True, targeting="one_step").fit(data())
    with pytest.raises((CapabilityError, ValueError)):
        estimator(cross_fit=True, n_folds=2).fit(data())


def test_units_and_caps():
    f = frame()
    f.Y = (
        f.V
        + f.W
        + 1.5 * f.V * f.W
        + f.A * (1 + f.V + 0.5 * f.W)
        + np.random.default_rng(50100).normal(size=len(f))
    )
    s = estimator(outcome_learner=LinearRegression())
    a = s.fit(data(f=f)).single()
    f.Y = 10 * f.Y + 42
    b = s.fit(data(f=f)).single()
    close(b.estimates["ate"].psi, 10 * a.estimates["ate"].psi)
    close(b.estimates["ate"].influence_curve, 10 * a.estimates["ate"].influence_curve)
    r = estimator(max_outer=1, max_iter=1, tol=1e-14).fit(data()).single()
    paired(r, estimator(guard=(), max_iter=1, tol=1e-14).fit(data()).single())
    assert r.fluctuations["mean"].converged
    stopped = estimator(max_iter=1, step_bound=1e-6).fit(data()).single()
    assert not stopped.fluctuations["mean"].converged
    assert not stopped.solved_corrections
    paired(stopped, estimator(guard=(), max_iter=1, step_bound=1e-6).fit(data()).single())
    capped = estimator(max_outer=1).fit(data(False)).single()
    assert capped.fluctuations["mean"].reduction.rounds == 1
    f = frame()
    f.loc[f.A == 1, "Y"] = 1
    r = estimator().fit(data(f=f)).single()
    assert not r.estimates["ate"].supplies_inference
    f.Y = 1.0
    with pytest.raises((DataError, ValueError)):
        estimator().fit(data(f=f))


def test_three_arms_and_difference():
    f = known.law.sample(2000, 36100, arms=3)
    d = CausalData.from_frame(
        f,
        outcome="Y",
        treatment="A",
        covariates=known.COVARIATES,
        treatment_probabilities=known.PROBABILITIES[3],
    )
    kw = {"estimands": ("ey", "ate"), "outcome_learner": known.OutcomeGLM("wrong", 3)}
    paired(estimator(**kw).fit(d).single(), estimator(guard=(), **kw).fit(d).single())
    r = estimator().fit(data()).single()
    e = r.contrast(lambda x: x[1] - x[0], ("ey0", "ey1"), gradient=lambda x: np.array([-1.0, 1.0]))
    close(e.influence_curve, r.estimates["ate"].influence_curve)
    close(e.psi, r.estimates["ate"].psi)


@pytest.mark.parametrize("kind", ["weighted", "strata", "clusters", "missing", "sample"])
@pytest.mark.parametrize("declared", [True, False])
def test_second_paths(kind, declared):
    from cleverly.estimators.serialize import dumps, loads

    f = frame()
    kw = {}
    f["site"] = (f.V > 0) * 1.0
    f["cluster"] = np.arange(len(f)) % 50
    f["wt"] = (np.arange(len(f)) % 3 != 0) * 1.0
    if kind == "weighted":
        kw.update(weights="wt")
        if declared:
            kw.update(mechanism_law="target")
    if kind == "strata":
        kw.update(strata=["site"])
    if kind == "clusters":
        kw.update(id="cluster")
    if kind == "missing":
        f["delta"] = (np.arange(len(f)) % 4 != 0) * 1.0
        f.loc[f.delta == 0, "Y"] = np.nan
        kw.update(delta="delta")
    if kind == "sample" and declared:
        kw.update(mechanism_law="sample")
    d = CausalData.from_frame(
        f,
        outcome="Y",
        treatment="A",
        covariates=["V", "W", "site"],
        treatment_probabilities=PROBS if declared else None,
        **kw,
    )
    s = estimator(estimands=("ate",), n_bootstrap=4, missingness_learner=logit(), max_outer=2)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = s.fit(d).single()
    loaded = loads(dumps(r))
    assert loaded.nuisance.arm_decision == r.nuisance.arm_decision
    assert sum("Flexible reduced regressions" in str(item.message) for item in seen) == int(
        not d.has_missing_outcome
    )
    estimate = loaded.estimator.retarget(
        d, loaded.nuisance, estimands=("ate",), conditions=loaded.config.support_conditions
    )[0]["ate"]
    close(estimate.psi, r.estimates["ate"].psi)
    if d.has_missing_outcome:
        # The replay uses the supplied conditions without repeating the fit's score check.
        original = s.retarget(
            d, r.nuisance, estimands=("ate",), conditions=r.config.support_conditions
        )[0]["ate"]
        assert estimate.support == original.support
        assert loaded.estimates["ate"].support == r.estimates["ate"].support
    else:
        assert estimate.support.label == r.estimates["ate"].support.label
    if not d.has_missing_outcome and declared:
        plain = estimator(
            estimands=("ate",), guard=(), n_bootstrap=4, missingness_learner=logit(), max_outer=2
        )
        assert s._planned_fits(d).total_fits == plain._planned_fits(d).total_fits
        paired(r, plain.fit(d).single())
        if kind == "clusters":
            close(
                np.bincount(f.cluster, weights=estimate.influence_curve),
                np.bincount(f.cluster, weights=r.estimates["ate"].influence_curve),
            )


def test_blind_to_rows():
    s = estimator(reduced_outcome_learner=Means(5))
    first = s._arm_decision(data())
    f = frame().iloc[:250].copy()
    f["weight"] = np.arange(len(f)) % 5
    f.Y = 1 - f.Y
    f.A = 1 - f.A
    f.V = 0.0
    assert first == s._arm_decision(data(f=f, weights="weight", mechanism_law="target"))
    simple = estimator(reduced_outcome_learner=Means(4))
    r = simple.fit(data()).single()
    with pytest.raises(DataError, match="cached DR-TMLE"):
        s.retarget(r.data, r.nuisance, estimands=("ate",))
    with pytest.raises(DataError, match="cached DR-TMLE"):
        simple.retarget(r.data, replace(r.nuisance, reduced=None), estimands=("ate",))


def test_every_draw_is_checked_before_a_sweep():
    from cleverly.sensitivity import truncation_curve

    r = (
        estimator(cross_fit=True, repeats=2, n_folds=5, reduced_crossfit="pooled")
        .fit(data())
        .single()
    )
    first, second = r._repeats
    broken = replace(second, nuisance=replace(second.nuisance, arm_decision=None))
    changed = replace(r, _repeats=(first, broken))
    assert not changed.diagnostics.capability("truncation_curve").available
    with pytest.raises(DataError, match="cached DR-TMLE"):
        truncation_curve(changed, bounds=[(0.01, 0.99)])


def test_labelled_declaration_is_bound_by_arm():
    f = frame()
    f["A"] = np.where(f.A == 1, "treated", "control")
    d = CausalData.from_frame(
        f,
        outcome="Y",
        treatment="A",
        covariates=["V", "W"],
        treatment_probabilities={"treated": "p1", "control": "p0"},
    )
    r = estimator().fit(d).single()
    close(r["ate"].psi, 0.05353263055081359)
    for arm, values in enumerate(("p0", "p1")):
        close(r.nuisance.propensity.arm(arm), f[values].to_numpy())


def support_frame():
    i = np.arange(480)
    return pd.DataFrame(
        {
            "A": i % 2,
            "V": np.sin(i),
            "W": np.cos(i),
            "Y": (i % 7 < 3).astype(float),
            "site": i // 240,
            "p0": 0.5,
            "p1": 0.5,
            "weight": 1.0,
        }
    )


def support_data(f, strata):
    return CausalData.from_frame(
        f,
        outcome="Y",
        treatment="A",
        covariates=["V", "W", "site"],
        strata=["site"] if strata else None,
        weights="weight",
        treatment_probabilities=PROBS,
        mechanism_law="target",
    )


@pytest.mark.parametrize("strata", [False, True])
def test_unused_arm_weight(strata):
    from cleverly.estimators.serialize import dumps, loads

    f = support_frame()
    f.loc[f.A == 1, "weight"] = 0.0
    d = support_data(f, strata)
    names = ("ey0",)
    s = estimator(estimands=names)
    r = s.fit(d).single()
    # At constant declared odds the solved intercept balances the observed mean.
    assert r.estimates["ey0"].psi == pytest.approx(f.loc[f.A == 0, "Y"].mean())
    cached = loads(dumps(r))
    replay = cached.estimator.retarget(d, cached.nuisance, estimands=names)[0]
    assert replay["ey0"].psi == r.estimates["ey0"].psi
    with pytest.raises(DataError, match="treatment arm 1"):
        cached.estimator.retarget(d, cached.nuisance, estimands=("ey1",))


def test_narrow_arm_bootstrap():
    f = support_frame()
    f.loc[f.A == 1, "weight"] = 0.0
    d = support_data(f, False)
    names = ("ey0",)
    assert estimator()._bootstrap_point_estimates(d, None, names) == estimator(
        estimands=names, guard=()
    )._bootstrap_point_estimates(d, None, names)


@pytest.mark.parametrize("strata, repeats", [(True, 1), (True, 2), (False, 1)])
def test_fold_arm_weight(monkeypatch, strata, repeats):
    from cleverly import SplitPlan
    from cleverly.learners import random_partition

    f = support_frame()
    draws = [random_partition(len(f), 5, seed=j) for j in range(repeats)]
    held = f.A == 1
    if strata:
        held &= f.site == 1
    f.loc[held & (draws[-1].assignment != 0), "weight"] = 0
    d = support_data(f, strata)
    s = estimator(
        cross_fit=True,
        n_folds=5,
        repeats=repeats,
        reduced_crossfit="pooled",
        reduced_outcome_learner=Means(3),
        split_plan=SplitPlan.from_folds(draws),
    )

    def unexpected(*args, **kwargs):
        pytest.fail("learner fitting started")

    monkeypatch.setattr(DRTMLE, "_fit_nuisances", unexpected)
    with pytest.raises(DataError, match=rf"treatment arm 1 .*repeat {repeats - 1}, outer fold 0"):
        s.fit(d)


@pytest.mark.parametrize("strata", [False, True])
def test_needed_arm_weight(monkeypatch, strata):
    f = support_frame()
    lost = f.A == 1
    if strata:
        lost &= f.site == 1
    f.loc[lost, "weight"] = 0

    def unexpected(*args, **kwargs):
        pytest.fail("learner fitting started")

    monkeypatch.setattr(DRTMLE, "_fit_nuisances", unexpected)
    where = "baseline stratum" if strata else "the sample"
    with pytest.raises(DataError, match=f"treatment arm 1 in {where}"):
        estimator(estimands=("ey1",)).fit(support_data(f, strata))


def test_absent_arm_in_stratum():
    f = support_frame()
    d = support_data(f.loc[(f.A == 0) | (f.site == 0)].reset_index(drop=True), True)
    with pytest.raises(DataError, match="arm 1 in stratum"):
        estimator(estimands=("ey0",)).fit(d)


@pytest.mark.parametrize("case", ["sample", "stratum", "missing", "fold", "pair", "bootstrap"])
def test_guard_training_weight(monkeypatch, case):
    from cleverly import SplitPlan
    from cleverly.bases import Linear, Modifiers
    from cleverly.effect_modification import EffectModification
    from cleverly.learners import random_partition

    f = support_frame()
    options = {"estimands": ("ey0",), "reduced_outcome_learner": LinearRegression()}
    roles = {"treatment_probabilities": PROBS, "mechanism_law": "target"}
    arm, where = "1", "the sample"
    lost = f.A == 1
    if case == "stratum":
        roles["strata"] = ["site"]
        lost &= f.site == 1
        where = "site=1"
    if case == "missing":
        f["delta"] = (f.index % 5 != 0).astype(float)
        f.loc[f.delta == 0, "Y"] = np.nan
        roles["delta"] = "delta"
        options.update(
            missingness_learner=logit(), reduced_outcome_learner=estimator().reduced_outcome_learner
        )
    if case == "fold":
        draws = [random_partition(len(f), 5, seed=j) for j in (0, 1)]
        lost &= draws[1].assignment != 0
        options.update(
            cross_fit=True,
            n_folds=5,
            repeats=2,
            split_plan=SplitPlan.from_folds(draws),
            reduced_crossfit="pooled",
        )
        where = "repeat 1, outer fold 0"
    if case == "pair":
        roles = {}
        arm = "C"
        f["A"] = ["ABC"[i % 3] for i in f.index]
        lost = arm == f.A
        options.update(
            estimands=None,
            effect_modification=EffectModification(
                Linear(["V"]), Modifiers(["V"]), "difference", treatment="B", reference="A"
            ),
        )
    f.loc[lost, "weight"] = 0
    d = CausalData.from_frame(
        f, outcome="Y", treatment="A", covariates=["V", "W", "site"], weights="weight", **roles
    )
    s = estimator(**options)

    def unexpected(*args, **kwargs):
        pytest.fail("guarded fit started a learner")

    monkeypatch.setattr(DRTMLE, "_fit_nuisances", unexpected)
    with pytest.raises(DataError) as exc:
        if case == "bootstrap":
            s._bootstrap_point_estimates(d, None, ("ey0",))
        else:
            s.fit(d)
    text = str(exc.value)
    assert arm in text and where in text and "weight" in text
    assert ("guard=()" in text) == (case != "stratum")
    assert ("Delete" in text) == (case == "pair")


@pytest.mark.parametrize("declared", [False, True])
def test_empty_cell_prediction(declared):
    f = support_frame()
    f.loc[f.A == 1, "weight"] = 0.0
    d = (
        support_data(f, False)
        if declared
        else CausalData.from_frame(
            f, outcome="Y", treatment="A", covariates=["V", "W", "site"], weights="weight"
        )
    )
    # Means defines an empty-bin prediction. Its untouched arm still balances.
    s = estimator(estimands=("ey0",), reduced_outcome_learner=Means(3), max_outer=2)
    assert s.fit(d).single().estimates["ey0"].psi == pytest.approx(f.loc[f.A == 0, "Y"].mean())
