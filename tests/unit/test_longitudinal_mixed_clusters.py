"""Cluster support through each visit of a longitudinal plan."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly.estimators.serialize import dumps, loads
from cleverly.interventions import Incremental, Shift, Stochastic
from cleverly.learners import GLM
from cleverly.longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    DynamicRegimen,
    ParametricGFormula,
    SequentialIPW,
)
from cleverly.longitudinal.estimator import _follow_arms

ROLES = {
    "outcome": "Y",
    "treatment": ["A", "B"],
    "baseline": ["W"],
    "time_varying": [[], ["L"]],
    "id": "g",
}
KEY = "ey_regimen[p]"


def panel(k=8):
    rng = np.random.default_rng([44426271, 71, 0, k, 1])
    g = np.repeat(np.arange(24), 30)
    u = rng.normal(0, 0.7, 24)[g]
    w = rng.integers(0, 2, len(g))
    a = (g < k).astype(int)
    l = rng.binomial(1, 1 / (1 + np.exp(-(-0.3 + 0.6 * a + 0.3 * w))))
    b = rng.binomial(1, 1 / (1 + np.exp(-(-0.4 + 0.8 * l))))
    y = rng.binomial(1, 1 / (1 + np.exp(-(-0.8 + 0.5 * a + 0.5 * l + 0.7 * b + u))))
    return pd.DataFrame({"W": w, "A": a, "L": l, "B": b, "Y": y, "g": g})


def policy(*mass):
    return Stochastic(lambda h: np.tile(mass, (len(h), 1)), str(mass), density_kind="known")


Q = policy(0.75, 0.25)
GAP = policy(0.4, 0.0, 0.6)


def fit(plan=(1, Q), *, frame=None, cls=LTMLE, options=None, other=None, **kwargs):
    plans = {"p": DynamicRegimen("p", plan)}
    settings = {"random_state": 44426271, "simultaneous": False, "treatment_learner": GLM()}
    if other is not None:
        plans["r"] = DynamicRegimen("r", other)
        settings["reference"] = "r"
    if cls is not SequentialIPW:
        settings["outcome_learner"] = GLM()
    if cls is ParametricGFormula:
        settings["n_draws"] = 40
    elif cls is not SequentialIPW:
        settings.update(n_folds=1, pseudo_learner=GLM())
    obj = cls(plans, **(settings | (options or {})))
    return obj.fit(panel() if frame is None else frame, **(ROLES | kwargs))


def check(e, k):
    assert e.effective_clusters == pytest.approx(k)
    if k >= 3:
        assert e.reference_df == pytest.approx(k - 2)
    else:
        assert e.inference == "no_cluster_variance_plugin"
        assert not e.supplies_inference
        assert np.isfinite(e.plugin_std_error)


@pytest.mark.parametrize(
    "cls,node",
    [
        (LTMLE, Q),
        (SDR, Q),
        (SequentialIPW, Q),
        (ParametricGFormula, Q),
        (IPSI, Incremental(2.0)),
        (IPSI, Incremental(500.0)),
    ],
)
def test_first_fixed(cls, node):
    check(fit((1, node), cls=cls).estimates[KEY], 8)


def test_support():
    d = panel()
    tri = d.assign(A=np.where(d.g < 8, 2 * (d.g % 2), 1), B=d.g % 3)
    for plan in [(GAP, GAP), (GAP, Q)]:
        frame = tri if plan[1] is GAP else tri.assign(B=d.B)
        r = fit(plan, frame=frame)
        arms = _follow_arms(r.data, tuple(r.fits.values()))
        assert len(arms) == 2
        np.testing.assert_array_equal(arms[0], d.g < 8)
        if plan[1] is GAP:
            np.testing.assert_array_equal(arms[1], (d.g < 8) & (d.g % 3 != 1))
        check(r.estimates[KEY], 5 if plan[1] is GAP else 8)


def test_reverse():
    d = panel()
    check(fit((Q, 1), frame=d.assign(B=(d.g % 5 < 2).astype(int))).estimates[KEY], 10)


@pytest.mark.parametrize("other", [(0, Q), (Q, Q)])
def test_contributors(other):
    r = fit(other=other)
    check(r.estimates["ate_regimen[p vs r]"], 8)


def test_weight():
    d = panel()
    for w, k in [(0.0, 7), (2.0, 81 / 11)]:
        check(fit(frame=d.assign(w=np.where(d.g == 0, w, 1.0)), weights="w").estimates[KEY], k)


def test_guard():
    d = panel(4)
    check(fit(frame=pd.concat([d] + [d[d.g == 0]] * 4, ignore_index=True)).estimates[KEY], 64 / 28)
    check(fit(frame=panel(2)).estimates[KEY], 2)
    check(fit(frame=panel(3)).estimates[KEY], 3)


def test_censor():
    d = panel()
    x = d.assign(C1=(d.g >= 2).astype(int), C2=(d.g >= 2).astype(int))
    x.loc[x.g < 2, ["L", "B", "Y"]] = np.nan
    r = fit(frame=x, censoring=["C1", "C2"], options={"censoring_learner": LogisticRegression()})
    assert [a.sum() for a in _follow_arms(r.data, tuple(r.fits.values()))] == [240, 180]
    check(r.estimates[KEY], 6)


def test_shift():
    d = panel().assign(B=np.random.default_rng([44426271, 76, 1, 1]).normal(size=720))
    r = fit(
        (1, Shift(0.2, cap=None)),
        frame=d,
        continuous_treatment=["B"],
        options={"ratio": "classifier", "treatment_learner": LogisticRegression()},
    )
    check(r.estimates[KEY], 8)


def test_splits():
    r = fit(options={"n_folds": 5, "repeats": 3})
    for split in r._repeats:
        check(split.estimates[KEY], 8)
    assert loads(dumps(r)).estimates[KEY].reference_df == 6


def test_controls():
    d = panel()
    check(fit((1, 1)).estimates[KEY], 8)
    check(fit((1, Incremental(2.0)), cls=ParametricGFormula).estimates[KEY], 8)
    check(fit((Q, Q)).estimates[KEY], 24)
    check(fit((policy(0.0, 1.0), Q)).estimates[KEY], 8)
    tri = d.assign(B=d.g % 3)
    tiny = policy(0.4, 1e-12, 0.6 - 1e-12)
    check(fit((1, tiny), frame=tri).estimates[KEY], 8)
    check(fit((Q, tiny), frame=tri).estimates[KEY], 24)
    check(fit((1, GAP), frame=tri).estimates[KEY], 5)
    check(
        fit(frame=d.sample(frac=1, random_state=44426271).reset_index(drop=True)).estimates[KEY], 8
    )
    check(fit(frame=d.assign(Y=5 + 10 * d.Y), family="gaussian").estimates[KEY], 8)
    assert not fit(frame=d.assign(Y=1)).estimates[KEY].supplies_inference
    with pytest.raises(TypeError):
        fit(strata="W")


def test_site_sums(monkeypatch):
    from cleverly.longitudinal import estimator

    g, i = np.divmod(np.arange(720), 30)
    d = pd.DataFrame(
        {
            "g": g,
            "W": i % 2,
            "A": (g < 8).astype(int),
            "L": i // 2 % 2,
            "B": i // 4 % 2,
            "Y": ((i + g) % 7 < 3).astype(int),
        }
    )
    e = fit(frame=d).estimates[KEY]
    check(e, 8)
    sums = e.influence_curve.reshape(24, 30).sum(axis=1)
    assert e.plugin_std_error**2 == pytest.approx(
        24 / 23 * np.sum((sums - sums.mean()) ** 2) / 720**2
    )
    monkeypatch.setattr(estimator, "_follow_arms", lambda *_: ())
    old = fit(frame=d).estimates[KEY]
    assert e.psi == old.psi
    assert e.plugin_std_error == old.plugin_std_error
    np.testing.assert_array_equal(e.influence_curve, old.influence_curve)


def test_msm():
    from cleverly.msm import MSM

    def matrix(label, horizon, frame):
        return np.column_stack((np.ones(len(frame)), np.full(len(frame), float(label == "p"))))

    msm = MSM(design=matrix, terms=("intercept", "arm"), link="identity", design_kind="known")
    e = fit(other=(0, Q), options={"msm": msm, "reference": None}).estimates["msm_regimen[arm]"]
    assert e.effective_clusters == 24
    assert e.reference_df == pytest.approx(13.63268688)


def test_refit():
    r = fit(options={"n_folds": 5})
    check(r.estimates[KEY], 8)
    check(r.estimator.refit(r.data).estimates[KEY], 8)


def test_event():
    d = panel()
    x = d.assign(Y1=(d.index % 13 == 0).astype(int), Y2=d.Y)
    x.loc[x.Y1 == 1, ["L", "B", "Y2"]] = np.nan
    r = fit(frame=x, outcome=["Y1", "Y2"])
    f = next(f for f in r.fits.values() if f.horizon == 2)
    first, second = _follow_arms(r.data, (f,))
    np.testing.assert_array_equal(first, d.g < 8)
    np.testing.assert_array_equal(second, (d.g < 8) & (x.Y1 == 0))


def test_unrestricted_contrast():
    r = fit((Q, Q), other=(1, 1))
    check(r.estimates[KEY], 24)
    check(r.estimates["ate_regimen[p vs r]"], 8)


def test_two_shifts():
    rng = np.random.default_rng([44426271, 76, 1, 1])
    d = panel().assign(B=rng.normal(size=720), A=rng.normal(size=720))
    r = fit(
        (Shift(0.1, cap=None), Shift(0.2, cap=None)),
        frame=d,
        continuous_treatment=["A", "B"],
        options={"ratio": "classifier", "treatment_learner": LogisticRegression()},
    )
    check(r.estimates[KEY], 24)


def test_reason_and_reload():
    d = panel(4)
    r = fit(frame=pd.concat([d] + [d[d.g == 0]] * 4, ignore_index=True))
    for result in (r, loads(dumps(r))):
        for detail in ("short", "full"):
            note = result.summary(detail=detail).note("no_inference").text
            assert KEY in note and "2.29" in note
