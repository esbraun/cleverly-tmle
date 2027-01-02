"""Constant outcomes leave a component out of the plug-in variance."""

from dataclasses import replace
from importlib import import_module

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly as c
from cleverly.estimators import TMLE, AdaptiveIPTW
from cleverly.inference.influence import constant_outcome_cells

ARM = "constant_arm_cell_plugin"
NODE = "constant_node_plugin"


@pytest.fixture(params=[0.0, 5.0])
def cost(request):
    return request.param


def frame(cost, binary=False, n=600):
    rng = np.random.default_rng(5)
    w = rng.normal(size=n)
    v = rng.binomial(1, 0.5, n)
    a = rng.binomial(1, 0.5, n)
    m = rng.binomial(1, 0.3 + 0.3 * a)
    y = rng.binomial(1, 0.4, n) if binary else rng.gamma(2, 2.5, n)
    return pd.DataFrame({"W": w, "V": v, "A": a, "M": m, "Y": np.where(a, y, cost)})


def settings(binary=False):
    return dict(
        outcome_learner=LogisticRegression() if binary else LinearRegression(),
        treatment_learner=LogisticRegression(),
        random_state=1,
        **({} if binary else {"q_bounds": (0.0, 100.0)}),
    )


def point(d, targets=("ate", "att", "atc", "ey0", "ey1"), binary=False, options=None, **kwargs):
    return (
        TMLE(estimands=targets, **settings(binary), **(options or {}))
        .fit(d, outcome="Y", treatment="A", covariates=["W", "V"], **kwargs)
        .single()
    )


def held(result):
    return {name for name, e in result.estimates.items() if e.inference in (ARM, NODE)}


@pytest.mark.parametrize(
    "targets", [("att",), ("atc",), ("att", "atc"), ("att", "atc", "ate", "ey0", "ey1", "ey_obs")]
)
def test_t1_read_arms(cost, targets, monkeypatch):
    d = frame(cost)
    # Compare the raw builder output before the arm leverage correction.
    monkeypatch.setattr(TMLE, "_with_leverage", lambda self, result, *a, **kw: result)
    result = point(d, targets)
    assert held(result) == set(targets) - {"ey1", "ey_obs"}
    monkeypatch.setattr(
        import_module("cleverly.estimators.tmle"),
        "constant_outcome_cells",
        lambda *a, **k: frozenset(),
    )
    other = point(d, targets)
    for name, e in result.estimates.items():
        assert e.psi == other.estimates[name].psi
        assert e.plugin_std_error == other.estimates[name].plugin_std_error


def test_t2_scale(cost):
    from cleverly._inference_status import status_record

    assert "equal within numerical tolerance" in status_record(ARM).reason
    d = frame(cost)
    d.loc[np.flatnonzero(d.A == 0)[0], "Y"] = cost + 1.0e-7
    assert not held(point(d))

    def constant(x, y):
        return 0 in constant_outcome_cells([x, y, 10.0, 20.0], [0, 0, 1, 1], np.arange(4))

    assert not constant(cost, cost + 1e-8)
    assert constant(0.1 + 0.2, 0.3)
    assert constant(0.0, 5.6e-17)
    assert not constant(0.0, 1.0)
    assert not constant(0.0, 100.0)
    assert constant(1e15, 1e15 + 1)


@pytest.mark.parametrize("binary,cost_value", [(True, 0.0), (False, 0.0), (False, 5.0)])
def test_t3_pairs(binary, cost_value):
    d = frame(cost_value, binary)
    d.loc[d.A == 0, "A"] = 2
    d.loc[(d.A == 1) & (d.V == 0), "A"] = 0
    d["V"] = np.arange(len(d)) % 2
    fit = point(d, ("att", "atc"), binary)
    assert len(fit.estimates) == 4
    for name, e in fit.estimates.items():
        assert (e.inference == ARM) == name.startswith(("att[2", "atc[2"))
    assert len(held(fit)) == 2
    from cleverly.inference.multiplier import simultaneous_bands

    assert fit.simultaneous is None
    good = {k: v for k, v in fit.estimates.items() if v.supplies_inference}
    assert simultaneous_bands(good, random_state=1) is not None


def test_t4_treated(cost):
    d = frame(cost)
    assert held(point(d.assign(A=1 - d.A))) == {"ate", "att", "atc", "ey1"}


@pytest.mark.parametrize("binary,cost_value", [(True, 0.0), (False, 0.0), (False, 5.0)])
def test_t5_fixed_level(binary, cost_value):
    d = frame(cost_value, binary)
    mask = (d.A == 0) & (d.M == 0)
    d.loc[mask, "Y"] = np.arange(mask.sum()) % 2
    fits = TMLE(estimands=("ate", "att"), **settings(binary)).fit(
        d, outcome="Y", treatment="A", covariates=["W", "V"], intermediate="M"
    )
    assert held(fits[1.0]) == {"ate", "att"}
    assert not held(fits[0.0])


def test_t6_scored(cost):
    y = [cost, cost, 3.0, 7.0, 4.0, 8.0]
    assert constant_outcome_cells(
        y, [0, 0, 0, 0, 1, 1], np.arange(6), weights=[1, 1, 0, 1, 1, 1], observed=[1, 1, 1, 0, 1, 1]
    ) == {0}


@pytest.mark.parametrize("options", [{}, {"repeats": 2}, {"cv_evaluation": True}])
def test_t7_stratum(cost, options):
    d = frame(cost)
    d.loc[(d.A == 0) & (d.V == 1), "Y"] = d.W.abs() + 2
    fit = point(d, ("ate",), options=options, strata="V")
    assert len(held(fit)) == 1
    assert "ate" not in held(fit)


def test_t10_declared_iptw(cost):
    d = frame(cost)
    fit = (
        AdaptiveIPTW(
            treatment_learner=LogisticRegression(),
            reduced_outcome_learner=LinearRegression(),
            cross_fit=False,
            random_state=0,
            simultaneous=False,
            estimands=["ey1", "ey0", "ate"],
        )
        .fit(
            d,
            outcome="Y",
            treatment="A",
            covariates=["W", "V"],
            treatment_probabilities=np.full((len(d), 2), 0.5),
            strata="V",
        )
        .single()
    )
    assert len(held(fit)) == 6
    assert all(name.startswith(("ey0", "ate")) for name in held(fit))


def study(d):
    return c.CausalStudy(
        d, design=c.PointTreatment(outcome="Y", treatment="A", adjustment=["W", "V"])
    )


def test_t8_regimes(cost):
    from cleverly.interventions import Incremental, Rule, Static

    for binary in (False, True):
        d = frame(0 if binary else cost, binary)
        fit = (
            TMLE(
                **settings(binary),
                interventions=[
                    Static(1),
                    Static(0),
                    Rule(lambda f: (f["V"] > 0).astype(int), "v", rule_kind="known"),
                ],
            )
            .fit(d, outcome="Y", treatment="A", covariates=["W", "V"])
            .single()
        )
        assert held(fit) == {
            "ey_regime[always 0]",
            "ey_regime[v]",
            "ate_regime[always 0 vs always 1]",
            "ate_regime[v vs always 1]",
        }
        fit = study(d).identify(c.IncrementalMean((Incremental(2.0),))).estimate(**settings(binary))
        assert held(fit) == {"ey_ipsi[odds x2]"}


def test_t9_cluster(cost):
    d = frame(cost)
    d["id"] = np.arange(len(d)) // 5
    fit = point(d, id="id")
    assert held(fit) == {"ate", "att", "atc", "ey0"}
    assert fit.estimates["ate"].plugin_std_error > 0


def trial(d):
    m = c.AdaptiveTMLEMethod(
        form="pooled",
        models=c.ModelSpec(
            outcome_learner=LinearRegression(), treatment_learner=LogisticRegression()
        ),
        cross_fitting=c.CrossFitting(enabled=False, learner_folds=3),
    ).with_overrides(random_state=7)
    return (
        c.CausalStudy(
            d,
            design=c.TrialWithExternalData(
                outcome="Y", treatment="A", adjustment=("W",), source="S"
            ),
        )
        .identify(c.TrialATE(population="trial"))
        .estimate(method=m)
    )


def test_t12_trial(cost):
    d = frame(cost)
    d["S"] = d.V
    for source in (0, 1):
        x = d.copy()
        x.loc[(x.A == 0) & (source == x.S), "Y"] = x.W.abs() + 1
        assert held(trial(x)) == ({"ate"} if source == 0 else set())


def score(d):
    from cleverly.bases import Linear, Modifiers

    e = study(d).identify(c.ConditionalContrast(Modifiers(["V"]), model=Linear(["V"])))
    return e.assess_score("score", computed_from=["W", "V"], score_kind="external", **settings())


def test_t13_score(cost):
    d = frame(cost)
    fit = score(d.assign(score=0.3 * d.W + d.V))
    assert held(fit) == {"risk_difference", "calibration[(intercept)]", "calibration[score]"}


def test_t17_floor(cost):
    from cleverly.estimators._outcome_floor import constant_arm_rows

    d = frame(cost)
    fit = point(d)
    np.testing.assert_array_equal(constant_arm_rows(fit.data, np.ones(len(d), bool)), d.A == 0)


def mediation(d, functional="natural", confounder=None, binary=False):
    from cleverly.data.mediation_data import MediationData
    from cleverly.estimators import MediationTMLE
    from cleverly.interventions import Incremental

    return MediationTMLE(
        functional=functional,
        interventions=[Incremental(2.0)] if functional == "incremental" else (),
        mediated_treatment_learner=LogisticRegression(),
        mediated_intermediate_learner=LogisticRegression(),
        n_folds=2,
        random_state=0,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        intermediate_learner=LogisticRegression(),
        pseudo_learner=LinearRegression(),
        q_bounds=None if binary else (0.0, 100.0),
        submodel_alpha=0.9995,
    ).fit(
        MediationData.from_design(
            d, outcome="Y", treatment="A", covariates=["W"], mediators=["M"], confounder=confounder
        )
    )


def test_t11_mediation(cost):
    fit = mediation(frame(cost))
    assert {"nde", "nte"} <= held(fit)
    assert fit.estimates["nie"].supplies_inference
    assert len(held(fit)) == 3


def panel(d, engine="LTMLE", **kw):
    import cleverly.longitudinal as longitudinal

    return getattr(longitudinal, engine)(
        {"always": 1, "never": 0}, reference="never", n_folds=2, **settings(), **kw
    ).fit(d, outcome="Y", treatment=["A"], baseline=["W", "V"])


@pytest.mark.parametrize("engine", ["LTMLE", "SDR"])
def test_t14_panel(cost, engine):
    with pytest.warns(Warning, match="Regimens with a constant outcome: never") as captured:
        fit = panel(frame(cost), engine)
    assert all("coarser grid" not in str(w.message) for w in captured)
    assert len(held(fit)) == 2
    assert all("never" in key for key in held(fit))


def test_t14a_clever(cost):
    from cleverly.longitudinal.sequential import constant_last_outcome

    d = frame(cost)
    fit = panel(d)
    never = next(f for f in fit.repeats[0].fits.values() if f.regimen.label == "never")
    step = never.steps[0]
    assert constant_last_outcome(
        fit.data, replace(never, steps=(replace(step, trained_on=np.ones(len(d), bool)),))
    )


def test_t16_reason(cost):
    from cleverly._support import score_reason
    from cleverly.estimators.tmle import _score_equations
    from cleverly.validation.score import score_check

    fit = point(frame(cost))
    repeat = fit._repeats[0]
    f = repeat.fluctuations["mean"]
    for j in (0, 1):
        values = np.zeros_like(f.score)
        values[j] = 1.0
        altered = replace(
            fit,
            _repeats=(
                replace(
                    repeat, fluctuations={**repeat.fluctuations, "mean": replace(f, score=values)}
                ),
            ),
        )
        reason = score_reason(_score_equations(altered, score_check(altered)))
        if j:
            assert reason and "h1" in reason
        else:
            assert reason is None


def test_t19_patterns(cost):
    from types import SimpleNamespace

    from cleverly.estimators.tmle import _coefficients_on_constant_cells

    design = np.repeat(np.array([[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]]]), 2, axis=0)
    weights = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])[:, None]
    msm = SimpleNamespace(design=design, weights=weights, arms=(0.0,))
    valid = np.ones(6, bool)
    assert _coefficients_on_constant_cells(
        np.array([cost, cost, 2.0, 3.0, 4.0, 5.0]),
        np.zeros(6),
        valid,
        valid,
        msm=msm,
        contrast=None,
    ) == {0.0}


def curve(d, binary=False):
    from cleverly.bases import Modifiers

    return (
        study(d)
        .identify(c.ConditionalContrast(Modifiers(["W"])))
        .targeting_curve(
            "S",
            computed_from=["W"],
            score_kind="external",
            n_half_samples=20,
            grid=(0.5, 1.0),
            groups=2,
            **settings(binary),
        )
    )


@pytest.mark.parametrize("binary,cost_value", [(True, 0.0), (False, 0.0), (False, 5.0)])
def test_t20_sets(binary, cost_value):
    d = frame(cost_value, binary)
    d["S"] = d.W
    table = curve(d, binary).to_frame()
    assert (
        table[["std_error", "lower", "upper", "band_lower", "band_upper", "p_value"]]
        .isna()
        .all()
        .all()
    )
    for top in (True, False):
        x = d.copy()
        vary = (d.A == 0) & ((d.S.median() < d.S) != top)
        x.loc[vary, "Y"] = np.arange(vary.sum()) % 2
        result = curve(x, binary)
        assert np.isnan(result.rows("toc")[0]["std_error"])
        assert bool(np.isnan(result.rows("gain")[0]["std_error"])) == top
        assert sum(np.isnan(row["std_error"]) for row in result.rows("group_effect")) == 1


def two_visits(cost):
    d = frame(cost)
    d["B"] = np.arange(len(d)) % 2
    return d


def test_t14_rounding():
    from cleverly.longitudinal import LTMLE

    # Rounding noise in one arm is judged against the outcomes of the whole sample.
    d = frame(0.0)
    d.loc[d.A == 0, "Y"] = 1e-15 * (1 + (d.W > 0))
    fit = LTMLE({"always": 1, "never": 0}, reference="never", **settings()).fit(
        d, outcome="Y", treatment=["A"], baseline=["W", "V"]
    )
    assert [k for k, e in fit.estimates.items() if e.supplies_inference] == ["ey_regimen[always]"]


def test_t14b_separation():
    from types import SimpleNamespace

    from cleverly.longitudinal import LTMLE
    from cleverly.longitudinal.estimator import _separated
    from cleverly.longitudinal.sequential import constant_nodes

    d = two_visits(5.0)
    fit = LTMLE({"never": 0, "always": 1}, **settings()).fit(
        d, outcome="Y", treatment=["B", "A"], baseline=["W"]
    )
    never = next(f for f in fit.repeats[0].fits.values() if f.regimen.label == "never")
    assert 2 not in constant_nodes(never)
    altered = replace(
        never,
        steps=tuple(
            replace(step, fluctuation=SimpleNamespace(rooted=False)) if step.time == 2 else step
            for step in never.steps
        ),
    )
    assert _separated(altered)
    assert len(held(fit)) == 2


def test_t15_carried_prediction():
    from cleverly.longitudinal import LTMLE
    from cleverly.longitudinal.sequential import constant_last_outcome

    d = two_visits(5.0)
    d["Y"] = d.W.abs() + 2
    fit = LTMLE({"never": 0, "always": 1}, **settings()).fit(
        d, outcome="Y", treatment=["B", "A"], baseline=["W"]
    )
    for f in fit.repeats[0].fits.values():
        changed = replace(
            f,
            steps=tuple(
                replace(
                    step,
                    pseudo_outcome=np.full(len(d), 0.5),
                    regression_target=np.full(len(d), 0.5),
                )
                if step.time == 1
                else step
                for step in f.steps
            ),
        )
        assert not constant_last_outcome(fit.data, changed)
    assert not held(fit)


@pytest.mark.parametrize(
    "consumer", ["saved", "contrast", "band", "omitted_confounding", "marginal_bounds", "evalue"]
)
def test_t18_consumers(cost, consumer):
    from cleverly.estimators.serialize import dumps, loads
    from cleverly.inference.multiplier import simultaneous_bands

    fit = point(frame(cost), ("att", "ey1"))
    if consumer == "omitted_confounding":
        fit = study(frame(cost)).identify(c.ATT()).estimate(**settings())
    if consumer == "saved":
        assert loads(dumps(fit))["att"].inference == ARM
    elif consumer == "contrast":
        assert fit.contrast(lambda x: x[0] - x[1], ("att", "ey1")).inference == ARM
    else:
        with pytest.raises(ValueError) as error:
            if consumer == "band":
                simultaneous_bands(fit.estimates)
            elif consumer == "omitted_confounding":
                _ = fit.sensitivity.omitted_confounding(estimand="att").ci_lower
            else:
                getattr(fit.sensitivity, consumer)(estimand="att")
        assert "arm" in str(error.value).lower()


@pytest.mark.parametrize(
    "engine", ["LTMLE", "SDR", "IPSI", "SequentialIPW", "SequentialGComputation", "RieszLTMLE"]
)
def test_t14_repeated(cost, engine):
    import cleverly.longitudinal as longitudinal
    from cleverly.interventions import Incremental
    from cleverly.longitudinal.data import Repeated
    from cleverly.riesz.longitudinal import RieszLTMLE

    d = two_visits(cost)
    d["Y1"] = 10 + d.W
    d["Y2"] = cost
    fields = {
        "outcome": Repeated(["Y1", "Y2"]),
        "treatment": ["A", "B"],
        "baseline": ["W"],
        "time_varying": [[], []],
    }
    cls = RieszLTMLE if engine == "RieszLTMLE" else getattr(longitudinal, engine)
    options = {} if engine.startswith("Sequential") else dict(n_folds=2, **settings())
    model = cls({"up": Incremental(2.0)} if engine == "IPSI" else {"never": 0}, **options)
    if engine.startswith("Sequential") or engine == "RieszLTMLE":
        with pytest.raises(ValueError):
            model.fit(d, **fields)
        return
    result = model.fit(d, **fields)
    assert [e.inference == NODE for e in result.estimates.values()] == [False, True]


@pytest.mark.parametrize("engine", ["SequentialIPW", "SequentialGComputation", "RieszLTMLE"])
def test_t14_end(cost, engine):
    import cleverly.longitudinal as longitudinal
    from cleverly.learners import GLM
    from cleverly.riesz.longitudinal import RieszLTMLE

    cls = RieszLTMLE if engine == "RieszLTMLE" else getattr(longitudinal, engine)
    options = (
        dict(n_folds=2, **settings())
        if engine == "RieszLTMLE"
        else {"treatment_learner": GLM(), "random_state": 1, "q_bounds": (0.0, 100.0)}
    )
    result = cls({"never": 0, "always": 1}, reference="never", **options).fit(
        frame(cost), outcome="Y", treatment=["A"], baseline=["W"]
    )
    assert len(held(result)) == 2
    assert all(e.supplies_inference for k, e in result.estimates.items() if k not in held(result))


def test_t14a_mixed(cost):
    from cleverly.longitudinal import LTMLE, DynamicRegimen

    d = frame(cost)

    def run(d):
        rule = DynamicRegimen("by V", (lambda h: np.asarray(h["V"]),), rule_kind="known")
        return LTMLE([rule], n_folds=2, **settings()).fit(
            d, outcome="Y", treatment=["A"], baseline=["W", "V"]
        )

    assert held(run(d)) == {"ey_regimen[by V]"}
    d.loc[d.A == d.V, "Y"] = cost
    assert len(held(run(d))) == 1


@pytest.mark.parametrize("scheme", ["pooled", "fold"])
@pytest.mark.parametrize("ratio", [0.5, 2.0])
@pytest.mark.parametrize("binary", [False, True])
def test_t16_columns(cost, scheme, ratio, binary):
    from cleverly._support import score_reason
    from cleverly.estimators.tmle import _score_equations
    from cleverly.validation.score import score_check

    fit = point(
        frame(0 if binary else cost, binary),
        ("ey",),
        binary=binary,
        options={"targeting_scheme": scheme, "stopping": "scaled_var", "n_folds": 2},
    )
    repeat = fit.repeats[0]
    f = repeat.fluctuations["mean"]

    def inject(part):
        bars = np.array([1e-3, 1e-6])
        return replace(
            part,
            score=np.array([3.0, ratio]) * bars / repeat.nuisance.scaler.range,
            thresholds=bars,
            rule_ratio=3.0,
        )

    if scheme == "fold":
        assert f.thresholds is None
        changed = replace(f, folds=tuple(inject(fold) for fold in f.folds), rule_ratio=134.0)
    else:
        changed = inject(f)
    altered = replace(fit, _repeats=(replace(repeat, fluctuations={"mean": changed}),))
    reason = score_reason(_score_equations(altered, score_check(altered)))
    if ratio > 1:
        assert reason and "2 times" in reason and "h1" in reason
        if scheme == "fold":
            assert "fold" in reason
    else:
        assert reason is None


def test_t16_signed():
    from types import SimpleNamespace

    from cleverly._support import score_reason
    from cleverly.validation.drtmle import CorrectionCheck, CorrectionRow
    from cleverly.validation.score import _correction_rows

    rows = tuple(
        CorrectionRow(0, 1.0, "1", k, x, x, 0, True) for k, x in [("D*_Q", -7.0), ("D*_g", 2.0)]
    )
    check = CorrectionCheck(rows, 1.0, 1e-8, 100, 10.0, cross_fitted=False)
    reason = score_reason(SimpleNamespace(rows=_correction_rows(check, n_repeats=1)))
    assert "7 times" in reason and "D*_Q" in reason


def survey(d, kind, three=False):
    from cleverly.data import CausalData

    group = np.arange(len(d)) // 20
    d["wt"] = 1.0
    columns = tuple(f"rep{i}" for i in range(30))
    for j, col in enumerate(columns):
        d[col] = (group != j) * 30 / 29
    fields = {}
    options = {"cross_fit": kind == "jackknife", "simultaneous": False}
    if kind == "jackknife":
        d["psu"] = group
        fields["id"] = "psu"
        options["cluster_variance"] = kind
    else:
        fields["weights"] = "wt"
        fields["replicates"] = c.ReplicateDesign(columns=columns, type="JK1")
        options["replicate_variance"] = kind
    data = CausalData.from_frame(d, outcome="Y", treatment="A", covariates=["W", "V"], **fields)
    return (
        TMLE(estimands=("att", "atc") if three else ("att", "ey1"), **settings(three), **options)
        .fit(data)
        .single()
    )


@pytest.mark.parametrize("kind", ["refit", "jackknife"])
def test_t3_refits(kind):
    d = frame(5.0)
    d["Y"] = np.where(d.A, d.M, 0)
    d["A"] = np.where(d.A, np.arange(len(d)) % 2, 2)
    result = survey(d, kind, True)
    d.loc[d.A == 2, "Y"] = d.M
    varying = survey(d, kind, True)
    for name, e in result.estimates.items():
        if "[2" in name:
            assert e.inference == ARM
        else:
            assert e.inference == varying[name].inference
            if kind == "jackknife":
                assert e.inference == "unmeasured_estimand_plugin"
                assert e.variance == pytest.approx(e.jackknife.jackknife_variance)
            else:
                assert e.variance == pytest.approx(e.replicate.refit_variance)


@pytest.mark.parametrize("kind", ["linearized", "refit", "jackknife"])
def test_t9_design(cost, kind):
    d = frame(cost)
    result = survey(d, kind)
    assert held(result) == {"att"}
    assert result["att"].plugin_std_error > 0
    assert result["ey1"].supplies_inference
    if kind == "refit":
        assert result["att"].plugin_std_error == survey(d, "linearized")["att"].plugin_std_error
    if kind != "linearized":
        d.loc[np.flatnonzero(d.A == 0)[0], "Y"] = cost + 1.0
        changed = survey(d, kind)["att"]
        assert not changed.supplies_inference
        if kind == "refit":
            assert changed.replicate.failed_replicates == (0,)
        else:
            assert changed.jackknife.failed_refits == (0,)


@pytest.mark.parametrize("fast", [False, True])
def test_t9_bootstrap(cost, fast, monkeypatch):
    from cleverly.inference.bootstrap import _bootstrap_design
    from cleverly.longitudinal import LTMLE, LongitudinalData, estimator

    d = frame(cost)
    exception = np.flatnonzero(d.A == 0)[0]
    d.loc[exception, "Y"] = cost + 1.0
    options = dict(n_folds=1, n_bootstrap=10, **settings())
    fields = {}
    if fast:
        fields["treatment_probabilities"] = np.full((len(d), 1), 0.5)
        options.pop("treatment_learner")
        options["pseudo_learner"] = LinearRegression()
    data = LongitudinalData.from_frame(
        d, outcome="Y", treatment=["A"], baseline=["W", "V"], **fields
    )
    called = []

    def track(name):
        original = getattr(estimator, name)

        def run(*args, **kwargs):
            called.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(estimator, name, run)

    track("run_index_bootstrap")
    track("run_bootstrap")
    fit = LTMLE({"never": 0, "always": 1}, reference="never", **options).fit(data)
    assert called == ["run_index_bootstrap" if fast else "run_bootstrap"]
    design = _bootstrap_design(data, n_replicates=10, resampling="auto", random_state=1)
    assert exception not in design.indices(data, design.draws[0])[0]
    b = fit.bootstrap
    assert b.n_failed == 0
    assert b.draws["ey_regimen[never]"][0] == pytest.approx(cost, abs=1e-10)
    assert b.std_errors["ey_regimen[never]"][0] == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("confounder", [None, "V"])
def test_t11_incremental(cost, confounder):
    result = mediation(frame(cost), "incremental", confounder)
    natural = {"ey_med_ipsi[natural]"} if confounder is None else set()
    assert held(result) == set(result.estimates) - natural
    static = mediation(frame(cost), "interventional", confounder)
    assert held(static) == {"ey_med[a=0,m=0]", "ide", "ite"}


def test_t11_binary():
    assert held(mediation(frame(0.0, True), binary=True)) == {"ey_med[a=0,m=0]", "nde", "nte"}


def test_t14_pooled(cost):
    from cleverly.longitudinal import ParametricGFormula

    d = frame(cost)

    def fit(data):
        return ParametricGFormula({"never": 0, "always": 1}, random_state=1, q_bounds=(0, 100)).fit(
            data, outcome="Y", treatment=["A"], baseline=["W"], family="gaussian"
        )

    assert not held(fit(d))
    assert len(held(fit(d.assign(Y=cost)))) == 3


def test_t18_replay(cost):
    result = study(frame(cost)).identify(c.ATT()).estimate(**settings())
    table = result.diagnostics.truncation_curve(bounds=[0.02, 0.04]).frame
    assert table.plugin_interval_lower.isna().all()
    assert table.plugin_interval_upper.isna().all()
    assert result.validate() is not None
    assert result.assess() is not None


def test_t1_custom(cost):
    from cleverly.targets import TARGETS, register

    def build(ctx):
        m = ctx.means[1.0]
        return [ctx.finish("custom_cost", m.psi, m.influence_curve, "level")]

    register(replace(TARGETS["ey1"], name="custom_cost", build=build, bounded=None))
    try:
        assert held(point(frame(cost), ("custom_cost",))) == {"custom_cost"}
    finally:
        TARGETS.pop("custom_cost")


@pytest.mark.parametrize(
    "route",
    ["one_step", "linear", "weighted", "ctmle", "drtmle", "riesz", "two_phase", "case_control"],
)
def test_t1_routes(cost, route):
    from cleverly.estimators import CTMLE, DRTMLE

    d = frame(cost)
    opts = settings()
    fields = {}
    cls = TMLE
    if route == "one_step":
        opts["targeting"] = "one_step"
    elif route == "linear":
        opts["fluctuation"] = "linear"
    elif route == "weighted":
        opts["target_weights"] = True
    elif route == "ctmle":
        cls = CTMLE
        opts.update(strategy="discrete", candidates=[("W", "V")])
    elif route == "drtmle":
        cls = DRTMLE
        opts.update(
            cross_fit=False,
            reduced_outcome_learner=LinearRegression(),
            reduced_treatment_learner=LogisticRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
        )
    elif route == "riesz":
        opts.pop("treatment_learner")
        effect = study(d).identify(c.ATE())
        if cost == 0:
            with pytest.raises(c.CleverlyError, match="logistic score has no root"):
                effect.estimate(method=c.RieszTMLEMethod(), **opts)
            return
        assert "ate" in held(effect.estimate(method=c.RieszTMLEMethod(), **opts))
        return
    elif route == "two_phase":
        d["sample"] = np.arange(len(d)) % 3 != 0
        d.loc[~d["sample"], ["A", "V"]] = np.nan
        fields.update(phase_two="sample", phase_one=["W", "Y"])
        opts.update(
            cross_fit=False,
            sampling_learner=LogisticRegression(),
            phase_one_learner=LinearRegression(),
        )
    elif route == "case_control":
        d = frame(0.0, True)
        opts = settings(True)
        opts.update(cross_fit=False)
        fields.update(case_control=c.CaseControl(prevalence=0.2))
    fit = (
        cls(estimands=("ate",), **opts)
        .fit(d, outcome="Y", treatment="A", covariates=["W", "V"], **fields)
        .single()
    )
    assert "ate" in held(fit)


def test_t2_original_units():
    from cleverly.longitudinal import LTMLE

    d = frame(5.0)
    d["Y"] = np.where(d.A, 101.0 + d.V, 100.3)
    d.loc[np.flatnonzero(d.A == 0)[0], "Y"] = np.nextafter(100.3, np.inf)
    scaled = (d.Y - 100.0) / 900.0
    assert np.ptp(scaled[d.A == 0].to_numpy()) > 8 * np.finfo(float).eps * scaled.max()
    opts = settings()
    opts["q_bounds"] = (100.0, 1000.0)
    fit = LTMLE({"never": 0}, **opts).fit(d, outcome="Y", treatment=["A"], baseline=["W"])
    assert len(held(fit)) == 1


def test_t14_msm(cost):
    from cleverly.longitudinal import LTMLE
    from cleverly.msm import MSM

    d = two_visits(cost)

    def design(label, horizon, rows):
        return np.column_stack([np.ones(len(rows)), np.full(len(rows), float(label != "never"))])

    for regimens in (
        {"never": 0, "always": 1},
        {"never": 0, "always": 1, "late": [0, 1], "early": [1, 0]},
    ):
        m = MSM(design=design, terms=("(intercept)", "treated"), design_kind="known")
        model = LTMLE(regimens, msm=m, n_folds=2, **settings())
        if cost == 0:
            with pytest.raises(ValueError):
                model.fit(d, outcome="Y", treatment=["B", "A"], baseline=["W"])
        else:
            fit = model.fit(d, outcome="Y", treatment=["B", "A"], baseline=["W"])
            assert held(fit) == set(fit.estimates)


def test_t14a_zero_weight(cost):
    from cleverly.longitudinal import LTMLE

    d = frame(cost)
    d["wt"] = 1.0
    d.loc[np.flatnonzero(d.A == 0)[0], ["Y", "wt"]] = [cost + 1.0, 0.0]
    fit = LTMLE({"never": 0}, **settings()).fit(
        d, outcome="Y", treatment=["A"], baseline=["W"], weights="wt"
    )
    assert len(held(fit)) == 1
    d["wt"] = 1.0
    fit = LTMLE({"never": 0}, **settings()).fit(
        d, outcome="Y", treatment=["A"], baseline=["W"], weights="wt"
    )
    assert not held(fit)


def test_t20_split(cost):
    from cleverly.bases import Linear, Modifiers

    effect = study(frame(cost)).identify(
        c.ConditionalContrast(Modifiers(["W"]), model=Linear(["W"]))
    )
    fit = effect.estimate(**settings())
    result = fit.effect_curve().diagnostics.targeting_curve(n_half_samples=20, random_state=4)
    assert result.to_frame().std_error.isna().all()
    assert result.summary() is not None
    assert result.plot() is not None


def test_t20_draws_and_ties(cost):
    from cleverly.targeting_curves import WITHHELD, _block_masks, half_sample_draws, targeting_fit

    d = frame(cost)
    d["S"] = d.W
    # A cut through a tied block shares the lone exception on both sides.
    order = np.argsort(d.W.to_numpy())
    middle = order[260:340]
    d.loc[middle, "S"] = d.W.median()
    i = middle[d.A.to_numpy()[middle] == 0][0]
    d.loc[i, "Y"] = cost + 1
    result = curve(d)
    row, anchor = result.rows("toc")
    assert row["tied_cut"] and np.isfinite(row["band_lower"])
    assert WITHHELD["anchor"] in anchor["status_reason"]
    masks = _block_masks(np.random.default_rng(1), 20, len(d))
    # Put a constant half-sample first, leaving all the sampled sets intact.
    masks = masks[np.argsort(masks[:, i])]
    assert not masks[0, i]
    draws = half_sample_draws(result.evaluation, n_half_samples=20, random_state=1, masks=masks)
    assert np.isfinite(draws["S"][("toc", 0.5)]).sum() == 20
    d["S"] = d.W
    d.loc[(d.A == 0) & (d.W.median() < d.W), "Y"] = cost
    d.loc[(d.A == 0) & (d.W.median() > d.W), "Y"] = d.W.abs()
    fit = point(d, ("ate",))
    paired = targeting_fit(
        fit,
        fit.data,
        {"S": d.S.to_numpy(), "R": np.arange(len(d))},
        pair=(1.0, 0.0),
        grid=(0.5, 1.0),
        groups=2,
        n_half_samples=20,
        random_state=1,
    )
    assert WITHHELD["constant"] in paired.rows("toc", "S - R")[0]["status_reason"]
    assert np.isfinite(paired.rows("toc", "R")[0]["std_error"])
    assert np.isnan(paired.rows("toc", "S")[0]["band_lower"])


def test_t16_stratum(cost):
    from cleverly._support import score_reason
    from cleverly.estimators.tmle import _score_equations
    from cleverly.validation.score import score_check

    d = frame(cost)
    d.loc[(d.A == 0) & (d.V == 1), "Y"] = d.W.abs() + 1
    fit = point(d, ("ey",), strata="V")
    assert held(fit) and "ey0" not in held(fit)
    repeat = fit._repeats[0]
    f = repeat.fluctuations["mean"]
    values = np.zeros_like(f.score)
    values[0] = 1.0
    altered = replace(
        fit, _repeats=(replace(repeat, fluctuations={"mean": replace(f, score=values)}),)
    )
    reason = score_reason(_score_equations(altered, score_check(altered)))
    assert reason and "h0" in reason


def test_t13_calibration(cost):
    d = frame(cost)
    d.loc[(d.A == 0) & (d.V == 1), "Y"] = d.W.abs() + 2
    result = score(d.assign(score=d.V))
    assert held(result) == {"calibration[(intercept)]", "calibration[score]"}


def test_t8_projection(cost):
    from cleverly.bases import Linear, Modifiers
    from cleverly.msm import MSM

    for binary in (True, False):
        d = frame(0 if binary else cost, binary)
        effect = study(d).identify(c.ConditionalContrast(Modifiers(["V"]), model=Linear(["V"])))
        fit = effect.estimate(**settings(binary))
        assert held(fit) == {"cate_projection[(intercept)]", "cate_projection[V]"}
        with pytest.raises(c.CleverlyError, match="arm"):
            fit.heterogeneity_test()
        curve_fit = fit.effect_curve()
        assert np.isfinite(curve_fit.predict(d)).all()
        with pytest.raises(c.CleverlyError, match="arm"):
            curve_fit.predict(d, interval=True)
        fit = (
            study(d)
            .identify(c.MSMProjection(MSM.linear(modifiers=("V",))))
            .estimate(**settings(binary))
        )
        assert held(fit) == {"msm[(intercept)]", "msm[a]", "msm[V]", "msm[a:V]"}


def test_t12_refit(cost):
    from cleverly.estimators.atmle_result import refit_trial_effect

    d = frame(cost)
    fit = trial(d.assign(S=d.V))
    assert held(refit_trial_effect(fit)) == {"ate"}


def test_t18_tilt(cost):
    from cleverly.sensitivity.missingness import missingness_tilt

    d = frame(cost)
    d["D"] = (np.arange(len(d)) % 7 != 0).astype(int)
    d.loc[d.D == 0, "Y"] = np.nan
    fit = point(d, ("ate", "att"), delta="D", options={"missingness_learner": LogisticRegression()})
    table = missingness_tilt(fit, [0.1]).to_frame()
    assert set(table.estimand) == {"ate", "att"}
    assert table.plugin_interval_lower.isna().all()
    assert table.plugin_interval_upper.isna().all()


def test_t18_refute(cost):
    result = point(frame(cost), ("att",))
    report = result.diagnostics.refute(
        estimand="att", tests=("subset", "placebo"), n_replicates=2, random_state=4
    )
    table = report.to_frame()
    assert set(table.test) == {"subset", "placebo"}
    assert table.loc[table.test == "subset", "verdict"].item() == "descriptive"


def test_t14_hazard_msm():
    from tests.unit.test_hazard_msm import LAW, _fit, _msm

    d = LAW.frame()
    result = _fit(LAW, _msm(), frame=d.assign(Y2=d.Y2 * 0))
    for e in result.estimates.values():
        assert (e.inference, e.support.label) == ("few_deciding_units_plugin", "experimental")


def test_t16_mechanism(cost):
    from cleverly._support import score_reason
    from cleverly.estimators.tmle import _score_equations
    from cleverly.interventions import Incremental
    from cleverly.validation.score import score_check

    fit = study(frame(cost)).identify(c.IncrementalMean((Incremental(2.0),))).estimate(**settings())
    repeat = fit._repeats[0]
    f = repeat.fluctuations["ipsi"]
    m = replace(f.mechanism, score=np.ones_like(f.mechanism.score))
    altered = replace(
        fit, _repeats=(replace(repeat, fluctuations={"ipsi": replace(f, mechanism=m)}),)
    )
    reason = score_reason(_score_equations(altered, score_check(altered)))
    assert reason and "mechanism" in reason


def test_t14b_survey(cost):
    from cleverly.longitudinal import LTMLE, LongitudinalData
    from cleverly.longitudinal.estimator import _refit_bound

    d = two_visits(cost)
    d["weight"] = 1.0
    columns = tuple(f"jk{i}" for i in range(30))
    for j, name in enumerate(columns):
        d[name] = (np.arange(len(d)) // 20 != j) * 30 / 29
    data = LongitudinalData.from_frame(
        d,
        outcome="Y",
        treatment=["B", "A"],
        baseline=["W"],
        weights="weight",
        replicates=c.ReplicateDesign(columns=columns, type="JK1"),
    )
    result = LTMLE({"never": 0, "always": 1}, n_folds=2, **settings()).fit(data)
    assert len(held(result)) == 2
    again = _refit_bound(result, result.repeats[0], (0.05, 1.0))
    assert held(again) == held(result)


def test_t17_separated(cost):
    from types import SimpleNamespace

    from cleverly.estimators.tmle import _separated_outside_constant_arms

    fit = point(frame(cost), ("ate",))
    repeat = fit._repeats[0]
    for code in (0, 1):
        record = SimpleNamespace(rows=fit.data.treatment == code)
        f = replace(repeat.fluctuations["mean"], separation=record)
        altered = replace(fit, _repeats=(replace(repeat, fluctuations={"mean": f}),))
        assert _separated_outside_constant_arms(altered) == bool(code)


def test_t8_discrete_policy(cost):
    from cleverly.interventions import ModifiedPolicy

    policies = [
        ModifiedPolicy("keep", apply=lambda a, h: a, policy_kind="known"),
        ModifiedPolicy("zero", apply=lambda a, h: np.zeros(len(a)), policy_kind="known"),
    ]
    for binary in (False, True):
        d = frame(0 if binary else cost, binary)
        result = (
            TMLE(policies=policies, **settings(binary))
            .fit(d, outcome="Y", treatment="A", covariates=["W", "V"])
            .single()
        )
        assert held(result) == {"ey_policy[zero]", "ate_policy[zero vs keep]"}


def test_t10_declared_regime(cost):
    from cleverly.interventions import Rule, Static

    d = frame(cost)
    result = (
        AdaptiveIPTW(
            treatment_learner=LogisticRegression(),
            reduced_outcome_learner=LinearRegression(),
            interventions=[Static(1), Static(0), Rule(lambda f: f["V"], "v", rule_kind="known")],
            estimands=["ey_regime"],
            cross_fit=False,
            simultaneous=False,
            random_state=0,
        )
        .fit(
            d,
            outcome="Y",
            treatment="A",
            covariates=["W", "V"],
            treatment_probabilities=np.full((len(d), 2), 0.5),
            strata="V",
        )
        .single()
    )
    assert held(result) == {
        "ey_regime[always 0]",
        "ey_regime[always 0][V=0]",
        "ey_regime[always 0][V=1]",
        "ey_regime[v]",
        "ey_regime[v][V=0]",
    }


def test_t19_limit(cost, monkeypatch):
    from types import SimpleNamespace

    module = import_module("cleverly.estimators.tmle")
    distinct = module.distinct_rows
    rng = np.random.default_rng(1)
    for _ in range(12):
        design = np.repeat(rng.normal(size=(3, 1, 2)), 2, axis=0)
        weights = np.array([[1.0], [1.0], [1.0], [1.0], [0.0], [0.0]])
        msm = SimpleNamespace(design=design, weights=weights, arms=(0.0,))
        y = np.array([0.1 + 0.2, 0.3, cost, cost + 1.0, 1.0, 2.0])

        def check(y=y, msm=msm):
            return module._coefficients_on_constant_cells(
                y, np.zeros(6), np.ones(6, bool), np.ones(6, bool), msm=msm, contrast=None
            )

        limited = check()
        with monkeypatch.context() as m:
            m.setattr(module, "distinct_rows", lambda *a, **kw: distinct(*a, limit=None))
            assert limited == check() == {0.0, 1.0}


def test_weighted_fifths():
    from cleverly.targeting_curves import targeting_fit

    rng = np.random.default_rng(0)
    n = 600
    w = rng.normal(size=n)
    a = rng.binomial(1, 0.5, n)
    wt = rng.uniform(0.5, 2, n)
    y = np.where(a, rng.gamma(2, 2.5, n), rng.gamma(2, 2, n))
    order = np.argsort(-w)
    rank = np.empty(n)
    rank[order] = np.cumsum(wt[order]) / wt.sum()
    # Include both blocks split by the cuts, with room to spare.
    y[(a == 0) & (rank > 0.58) & (rank < 0.82)] = 5
    d = pd.DataFrame({"W": w, "A": a, "Y": y, "wt": wt})
    fit = (
        TMLE(estimands=("ate",), **settings())
        .fit(d, outcome="Y", treatment="A", covariates=["W"], weights="wt")
        .single()
    )
    result = targeting_fit(
        fit, fit.data, {"s": w}, pair=(1.0, 0.0), groups=5, n_half_samples=20, random_state=1
    )
    groups = pd.DataFrame(result.estimates).query("quantity == 'group_effect'")
    assert groups.loc[groups.std_error.isna(), "q"].tolist() == pytest.approx([0.8])
    assert np.isfinite(groups.estimate).all()


def test_fit_scale_by_stratum():
    from cleverly.sensitivity.marginal import _named_targets, _withheld_status

    d = frame(5.0)
    d.Y = np.where(d.V, np.where(d.M, 0.1 + 0.2 - 0.3, 0.0), d.W.abs() + 1)
    fit = point(d, ("ate",), strata="V")
    assert held(fit) == {"ate[V=1]"}
    # Bounds can also ask for a mean that the fit did not report.
    assert _withheld_status(fit, _named_targets(fit)["ey1[V=1]"]) == ARM
    iptw = (
        AdaptiveIPTW(
            treatment_learner=LogisticRegression(),
            reduced_outcome_learner=LinearRegression(),
            cross_fit=False,
            random_state=0,
            simultaneous=False,
            estimands=["ate"],
        )
        .fit(
            d,
            outcome="Y",
            treatment="A",
            covariates=["W", "V"],
            treatment_probabilities=np.full((len(d), 2), 0.5),
            strata="V",
        )
        .single()
    )
    assert held(iptw) == {"ate[V=1]"}


def _failed_group(fit, group, column=None):
    from cleverly._support import score_reason
    from cleverly.estimators.tmle import _score_equations
    from cleverly.validation.score import score_check

    repeat = fit._repeats[0]
    f = repeat.fluctuations[group]
    score = np.ones_like(f.score)
    if column is not None:
        score[:] = 0
        score[column] = 1
    changed = replace(repeat, fluctuations={**repeat.fluctuations, group: replace(f, score=score)})
    altered = replace(fit, _repeats=(changed,))
    return score_reason(_score_equations(altered, score_check(altered)))


def test_joint_regime_kept():
    from cleverly.interventions import Static

    fit = (
        TMLE(**settings(), interventions=[Static(1), Static(0)])
        .fit(frame(5.0), outcome="Y", treatment="A", covariates=["W", "V"])
        .single()
    )
    assert _failed_group(fit, "regime") is not None


def test_withheld_att_dropped():
    fit = point(frame(5.0), ("att", "ey1"))
    assert _failed_group(fit, "att") is None


def test_corrections_by_arm():
    from cleverly.estimators import DRTMLE
    from cleverly.estimators.tmle import _score_equations
    from cleverly.validation.score import score_check

    fit = (
        DRTMLE(
            estimands=("ey0", "ey1"),
            cross_fit=False,
            reduced_outcome_learner=LinearRegression(),
            reduced_treatment_learner=LogisticRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
            **settings(),
        )
        .fit(frame(5.0), outcome="Y", treatment="A", covariates=["W", "V"])
        .single()
    )
    check = score_check(fit)
    rows = tuple(
        replace(row, score=1e6, passed=False) if row.kind == "correction" else row
        for row in check.rows
    )
    kept = _score_equations(fit, replace(check, rows=rows))
    corrections = [row for row in kept.rows if row.kind == "correction"]
    assert corrections and all(row.name.endswith("[1]") for row in corrections)
    assert corrections == [
        row for row in rows if row.kind == "correction" and row.name.endswith("[1]")
    ]


def test_score_fixed_level():
    d = frame(5.0)
    vary = (d.A == 0) & (d.M == 0)
    d.loc[vary, "Y"] = np.arange(vary.sum()) % 2
    fit = TMLE(estimands=("ey0", "ey1"), **settings()).fit(
        d, outcome="Y", treatment="A", covariates=["W", "V"], intermediate="M"
    )[1.0]
    assert _failed_group(fit, "mean", 0) is None
    assert _failed_group(fit, "mean", 1) is not None


def test_regimen_indicators():
    from cleverly.longitudinal import LTMLE
    from cleverly.msm import MSM

    def design(label, horizon, rows):
        return np.column_stack([np.full(len(rows), float(label == k)) for k in ("never", "always")])

    model = MSM(design=design, terms=("never", "always"), design_kind="known")
    fit = LTMLE({"never": 0, "always": 1}, msm=model, n_folds=2, **settings()).fit(
        two_visits(5.0), outcome="Y", treatment=["B", "A"], baseline=["W"]
    )
    assert held(fit) == {"msm_regimen[never]"}
    assert fit["msm_regimen[always]"].supplies_inference


def test_trial_refit_status():
    d = frame(5.0)
    fixed = trial(d.assign(S=d.V))
    d.loc[d.A == 0, "Y"] = d.W.abs() + 1
    varying = trial(d.assign(S=d.V))
    from cleverly.estimators.atmle_result import refit_trial_effect

    assert held(refit_trial_effect(varying, data=fixed.data)) == {"ate"}
    assert refit_trial_effect(fixed, data=varying.data)["ate"].supplies_inference


def test_cost_range():
    from sklearn.dummy import DummyRegressor

    d = frame(5.0)
    # Under imbalance a linear fluctuation can move even the scaled mean below zero.
    p = np.where(d.W > 0, 0.3, 0.7)
    d.A = np.random.default_rng(1).binomial(1, np.where(d.W > 0, 0.15, 0.85))
    d.Y = np.where(d.A, 1.0, 80.0) + d.W.abs()
    fit = (
        TMLE(
            estimands=("ate", "ey1"),
            fluctuation="linear",
            outcome_learner=DummyRegressor(strategy="constant", constant=0.5),
            treatment_learner=LogisticRegression(),
            q_bounds=(0.0, 100.0),
            cross_fit=True,
            random_state=1,
        )
        .fit(
            d,
            outcome="Y",
            treatment="A",
            covariates=["W", "V"],
            treatment_probabilities=np.column_stack([1 - p, p]),
        )
        .single()
    )
    assert fit["ey1"].psi < 0
    assert fit["ate"].supplies_inference


def test_modifier_scale_by_stratum():
    from cleverly.msm import MSM

    d = frame(5.0, n=1200)
    d.Y = np.where(d.V, 1e-4, 10.0) * (1 + d.W.abs())
    # Both arms vary in each stratum. Only one arm-by-modifier cell is constant.
    cell = (d.V == 1) & (d.M == 1) & (d.A == 0)
    d.loc[cell, "Y"] = 1e-4 + np.where(d.W[cell] > 0, 0.1 + 0.2 - 0.3, 0.0)
    fit = (
        TMLE(msm=MSM.linear(modifiers=("M",)), **settings())
        .fit(d, outcome="Y", treatment="A", covariates=["W", "V", "M"], strata="V")
        .single()
    )
    assert held(fit) == {"msm[M][V=1]", "msm[a:M][V=1]"}
