import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import TMLE
from cleverly.exceptions import DataError
from cleverly.interventions import JointPolicy, ModifiedPolicy
from cleverly.longitudinal import LTMLE, SDR
from cleverly.validation import planned_refits, refute
from cleverly.validation.longitudinal import _longitudinal_stagewise
from tests.longitudinal_mtp import MIXED_COLUMNS, mixed_regimens

seed = 74360129


def fit(
    k=0,
    mixed=False,
    cluster=False,
    known=False,
    engine=LTMLE,
    s=seed,
    n=480,
    q=0.94,
    ordinary=False,
    **settings,
):
    rng = np.random.default_rng(s)
    w, d, e = rng.normal(size=(3, n))
    a, b, y = (rng.random((3, n)) < 0.5).astype(int)
    f = pd.DataFrame(
        {
            "W": w,
            "D1": d,
            "D2": e,
            "F1": a,
            "F2": b,
            "Y": y,
            "L2": rng.normal(size=n),
            "wt": 1,
            "p": 0.5,
            "r": 0.5,
        }
    )
    if k:
        t = f.iloc[:k].copy()
        if not mixed and not ordinary:
            t = t.assign(W=(-200.0 if engine is SDR else 200.0), F1=1, F2=1, Y=1, p=0.001, r=0.999)
        f = pd.concat([f, t.assign(wt=0)], ignore_index=True)
    f["cl"] = f.index // 4
    if settings.pop("unequal", False):
        f["wt"] *= np.random.default_rng(5).uniform(0.3, 3, len(f) // 4 + 1)[f["cl"]]
    lr = LogisticRegression(C=np.inf, solver="newton-cholesky", tol=1e-11)
    if ordinary and mixed:
        lr = LogisticRegression(max_iter=500)
    kw = {
        "n_folds": 1,
        "random_state": s,
        "simultaneous": False,
        "g_bounds": (0.01, 1.0),
        "outcome_learner": lr,
        "pseudo_learner": LinearRegression(),
        "treatment_learner": lr,
    }
    cols = {"outcome": "Y", "baseline": ["W"], "time_varying": [[], []], "treatment": ["F1", "F2"]}
    plans = {"yes": 1, "no": 0}
    if mixed:
        cols = MIXED_COLUMNS.copy()
        plans = mixed_regimens(("dose up" if cluster else "natural",))
        kw.update(ratio="density", ratio_trim=q)
    if known:
        cols.update(
            mechanism_law="target",
            treatment_probabilities={"F1": {0: "r", 1: "p"}, "F2": {0: "r", 1: "p"}},
        )
    kw.update(settings)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        z = engine(plans, **kw).fit(f, weights="wt", id="cl" if cluster else None, **cols)
    return z


def test_identity():
    z = fit(mixed=True)
    np.testing.assert_array_equal(z.fits["natural"].ratio_trim.entries, 1)


def test_declared():
    assert fit(80, known=True).estimates.keys() == fit(known=True).estimates.keys()


@pytest.mark.parametrize("engine", [SDR, LTMLE])
def test_counts(engine):
    left, right = (_longitudinal_stagewise(fit(k, engine=engine)) for k in (0, 80))
    assert left.draw_max_share_truncated == right.draw_max_share_truncated
    a, b = left.rows, right.rows
    for x, y in zip(a, b, strict=True):
        if x.sdr:
            assert y.sdr.target_max == pytest.approx(x.sdr.target_max)
            assert y.sdr.bound_binding == x.sdr.bound_binding
        assert y.n_followed == x.n_followed
        assert y.share_at_risk_below_bound == x.share_at_risk_below_bound


@pytest.mark.parametrize("unequal", [False, True])
def test_cluster(unequal):
    # The expanded density design is rank deficient. Cholesky falls back to
    # L-BFGS, which can stop before the two equivalent weighted fits agree.
    density = LogisticRegression(C=np.inf, solver="newton-cg", tol=1e-11, max_iter=500)
    a, b = (
        fit(k, cluster=True, mixed=True, q=0.85, unequal=unequal, treatment_learner=density)
        for k in (0, 80)
    )
    for key, x in a.estimates.items():
        assert x.plugin_std_error == pytest.approx(b.estimates[key].plugin_std_error)


def one(a, h):
    return np.ones(len(a))


def example(exclude=False, seed=74360501):
    n = 600
    r = np.random.default_rng(seed)
    a, b = r.binomial(1, 0.18, (2, n))
    w, d = r.normal(size=(2, n))
    y = r.binomial(1, 1 / (1 + np.exp(-(0.3 * w + 0.4 * a + 0.3 * b + 0.2 * d))))
    f = pd.DataFrame({"A": a, "B": b, "W": w, "D": d, "Y": y})
    f["wt"] = 1 - a * b if exclude else 1
    change = ModifiedPolicy("one", apply=one, policy_kind="known")
    pol = JointPolicy("both", components={"A": change, "B": change}, policy_kind="known")
    lr = LogisticRegression(max_iter=500)
    z = (
        TMLE(
            policies=[pol],
            ratio="classifier",
            outcome_learner=lr,
            treatment_learner=lr,
            cross_fit=False,
            simultaneous=False,
            random_state=seed,
        )
        .fit(
            f,
            weights="wt",
            outcome="Y",
            covariates=["W"],
            treatment=["A", "B", "D"],
            continuous_treatment=["D"],
        )
        .single()
    )
    return z


def test_required():
    z = example()
    for call in (planned_refits, refute):
        with pytest.raises(DataError, match="combination"):
            call(
                z,
                estimand=next(iter(z.estimates)),
                tests=("random_common_cause",),
                sample_limit=80,
                random_state=74360506,
                n_replicates=3,
            )


def test_missing_before_sample():
    with pytest.raises(DataError, match="combination"):
        example(True)


def test_centering():
    from cleverly.inference.cluster import influence_covariance, influence_variance
    from cleverly.inference.influence import make_estimate
    from cleverly.inference.results import estimate_covariance

    curve = np.array([0.0, 2.0, 4.0, 0.0, 0.0, 0.0])
    assert influence_variance(curve) == pytest.approx(7 / 15)
    assert influence_variance(curve, positive_count=3) == pytest.approx(1 / 3)
    assert np.isnan(influence_variance(np.array([1.0, 0.0]), positive_count=1))
    matrix = np.column_stack([curve, -curve])
    wanted = np.cov(matrix[:3] / 2, rowvar=False) / 3
    np.testing.assert_allclose(influence_covariance(matrix, positive_count=3), wanted)
    estimates = {
        name: make_estimate(name, 0.3, col, n=6, positive_count=3, rule_widened=False)
        for name, col in zip(("a", "b"), matrix.T, strict=True)
    }
    np.testing.assert_allclose(estimate_covariance(estimates, ["a", "b"]), wanted)


def test_zero_curve():
    z = fit(80)
    for item in z.estimates.values():
        assert item.positive_count == 480
        np.testing.assert_array_equal(item.influence_curve[480:], 0)


def test_moving():
    z = fit(mixed=True, cluster=True, q=0.85)
    assert z.fits["dose up"].ratio_trim.trimmed_share > 0


def test_owned_cells():
    from types import SimpleNamespace as Box

    from cleverly.validation._sampled_refute import check_sample

    codes = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [1, 1]], float)
    data = Box(
        n=5,
        weights=np.array([1, 1, 1, 1, 0]),
        treatment_kind="vector",
        treatment_components=codes,
        component_levels=((0, 1), (0, 1)),
        component_names=("A", "B"),
    )
    shifted = np.stack([codes, np.ones_like(codes)], axis=1)
    policy = Box(
        names=("both",),
        shifted=shifted,
        mixing=np.array([[1.0, 0.0]]),
        component_rows=np.ones((5, 2), bool),
    )
    fit_result = Box(data=data, _repeats=[Box(nuisance=Box(policies=policy))])
    sample = np.array([0, 1, 2, 4])
    assert check_sample(fit_result, sample) == ()
    policy.mixing[:] = 0.5
    policy.component_rows[:3, 1] = False
    assert check_sample(fit_result, sample) == ()
    policy.component_rows[1, 1] = True
    with pytest.raises(DataError, match="A=1, B=1"):
        check_sample(fit_result, sample)
    data.weights[3] = 0
    assert check_sample(fit_result, sample) == ()


def test_strict_trim(monkeypatch):
    from types import SimpleNamespace

    from cleverly.longitudinal import ratio_trim

    data = SimpleNamespace(weights=np.ones(4))
    plan = SimpleNamespace(label="moving")
    values = np.ones((4, 1))
    values[-1] = np.nextafter(1.0, 2.0)
    monkeypatch.setattr(ratio_trim, "node_ratio_entries", lambda *args: values)
    trim = ratio_trim.trim_ratios(data, [plan], None, 0.5)["moving"]
    np.testing.assert_array_equal(trim.trimmed[:, 0], [False, False, False, True])


def test_zero_tilt_count():
    from cleverly.sensitivity.missingness import missingness_tilt

    w, a, delta, y = np.indices((2, 2, 2, 2)).reshape(4, -1)
    frame = pd.DataFrame({"W": w, "A": a, "Delta": delta, "Y": np.where(delta, y, np.nan)})
    f = pd.concat([frame] * 32 + [frame.assign(wt=0)] * 32, ignore_index=True).fillna({"wt": 1})
    lr = LogisticRegression()
    result = (
        TMLE(
            outcome_learner=lr,
            treatment_learner=lr,
            missingness_learner=lr,
            cross_fit=False,
            simultaneous=False,
            estimands=("ey1",),
            random_state=74360817,
        )
        .fit(f, outcome="Y", treatment="A", covariates=["W"], weights="wt", delta="Delta")
        .single()
    )
    row = missingness_tilt(result, [0.0]).to_frame().iloc[0]
    assert row["std_err"] == result["ey1"].std_error
    from cleverly.sensitivity._tilt_targeting import targeted_tilt_estimates
    from cleverly.sensitivity.missingness import _tilt_targets

    estimates, converged = targeted_tilt_estimates(
        result,
        result.repeats[0],
        list(_tilt_targets(result).values()),
        0.0,
        dict.fromkeys(result.data.arm_codes, 1.0),
    )
    assert converged
    from cleverly.inference.influence import apply_leverage

    assert estimates["ey1"].positive_count == 512
    assert (
        apply_leverage(estimates["ey1"], result["ey1"].leverage).std_error
        == result["ey1"].std_error
    )
