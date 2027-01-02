"""A treatment label can survive in the frame after its last weighted row is lost."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.data import CausalData
from cleverly.estimators import CTMLE, DRTMLE, TMLE, AdaptiveIPTW
from cleverly.exceptions import DataError
from cleverly.riesz import AnalyticRepresenter
from cleverly.riesz.engine import RieszTMLE


def _frame(k=3):
    rng = np.random.default_rng(764309)
    a = rng.integers(k, size=400)
    return pd.DataFrame(
        {
            "A": np.where(a == k - 1, "violet", a.astype(str)),
            "W": rng.normal(size=400),
            "Y": rng.integers(2, size=400),
            "S": np.arange(400) % 2,
            "wt": (a != k - 1).astype(float),
        }
    )


def _data(x, **kw):
    return CausalData.from_frame(
        x, treatment="A", outcome="Y", covariates=["W", "S"], weights="wt", **kw
    )


def _engine(cls=TMLE, **kw):
    if cls is RieszTMLE:
        kw.update(representer=AnalyticRepresenter())
    if cls is DRTMLE:
        kw.update(
            reduced_outcome_learner=LinearRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
        )
    return cls(
        treatment_learner=LogisticRegression(),
        outcome_learner=LogisticRegression(),
        random_state=764311,
        simultaneous=False,
        cross_fit=kw.pop("cross_fit", False),
        **kw,
    )


@pytest.fixture
def no_learning(monkeypatch):
    def fail(self, X, y, sample_weight=None):
        pytest.fail("a learner ran before the unsupported arm was refused")

    monkeypatch.setattr(LogisticRegression, "fit", fail)
    monkeypatch.setattr(LinearRegression, "fit", fail)


@pytest.mark.parametrize("cls", [TMLE, CTMLE, DRTMLE, AdaptiveIPTW, RieszTMLE])
def test_arm_without_weight(cls, no_learning):
    with pytest.raises(DataError, match="violet"):
        _engine(cls).fit(_data(_frame()))


@pytest.mark.parametrize(
    "k,options", [(2, {}), (2, {"estimands": ["ey1"]}), (3, {"reference": "violet"})]
)
def test_requested_arm(k, options, no_learning):
    with pytest.raises(DataError, match="violet"):
        _engine(**options).fit(_data(_frame(k)))


def test_stratum(no_learning):
    x = _frame()
    x.loc[x.S == 1, "wt"] = 1
    with pytest.raises(DataError, match="violet") as exc:
        _engine().fit(_data(x, strata=["S"]))
    assert "S=0" in str(exc.value)


@pytest.mark.parametrize("repeat", [0, 1])
def test_outer_training(repeat, no_learning):
    x = _frame()
    m = _engine(cross_fit=True, n_folds=5, repeats=repeat + 1)
    d = _data(x)
    seed = tuple(m.crossfit_plan(d).seeds())[repeat]
    _, test = next(iter(m._folds(d, seed)))
    x.loc[test, "wt"] = 1
    with pytest.raises(DataError, match="violet"):
        m.fit(_data(x))


@pytest.mark.parametrize("nested", [False, True])
def test_selection_training(nested, no_learning):
    x = _frame()
    m = _engine(CTMLE)
    d = _data(x)
    train, test = next(iter(m._selection_partition(d, 764311)))
    x.loc[test, "wt"] = 1
    if nested:
        _, valid = next(iter(m._nested_partition(d.subset(train), 764311)))
        x.loc[train[valid], "wt"] = 1
    with pytest.raises(DataError, match="violet"):
        m.fit(_data(x))


@pytest.mark.parametrize("target", ["ey0", "ey_obs"])
def test_unused_arm(target):
    result = _engine(estimands=[target]).fit(_data(_frame(2))).single()
    assert np.isfinite(result.estimates[target].psi)


def test_regime_support(no_learning):
    from cleverly.interventions import Static

    with pytest.raises(DataError, match="violet"):
        _engine(interventions=[Static("0"), Static("violet")]).fit(_data(_frame()))


def test_regime_skips_unused_arm():
    from cleverly.interventions import Static

    result = _engine(interventions=[Static("0"), Static("1")]).fit(_data(_frame())).single()
    assert all(np.isfinite(e.psi) for e in result.estimates.values())


def test_availability_and_plan(no_learning):
    from cleverly import ATE, CausalStudy, PointTreatment

    design = PointTreatment(treatment="A", outcome="Y", adjustment=("W", "S"), weights="wt")
    effect = CausalStudy(_frame(), design=design).identify(ATE())
    row = next(row for row in effect.available_methods() if row.name == "tmle")
    assert not row.available and "violet" in row.reason
    with pytest.raises(DataError, match="violet"):
        effect.planned_fits(method="tmle")


def test_no_respondent(no_learning):
    x = _frame()
    x["D"] = ((x.A != "violet") | (x.S == 1)).astype(int)
    x.loc[x.D == 0, "Y"] = np.nan
    x.loc[x.S == 0, "wt"] = 1
    with pytest.raises(DataError, match="violet"):
        _engine(missingness_learner=LogisticRegression()).fit(_data(x, delta="D"))


def test_policy_destination(no_learning):
    from cleverly.interventions import Shift

    x = _frame()
    x["A"] = x.A.map({"0": 0, "1": 1, "violet": 2})
    with pytest.raises(DataError, match="2"):
        _engine(policies=[Shift(1, cap=2)], estimands=["ey_policy"]).fit(_data(x))


def test_retarget_arm():
    x = _frame()
    d = _data(x)
    engine = _engine()
    result = engine.fit(d.with_weights(np.ones(d.n), estimated=False)).single()
    with pytest.raises(DataError, match="violet"):
        engine.retarget(d, result.repeats[0].nuisance, estimands=["ey"])


def test_lost_resample_is_not_an_estimate():
    from cleverly.validation.refute import refute

    x = _frame(2)
    x.loc[x.index[x.A == "violet"][:1], "wt"] = 1
    d = _data(x)
    fit = _engine(estimands=["ate"], n_bootstrap=20).fit(d).single()
    assert 0 < fit.bootstrap.n_failed < 20
    original = _engine(estimands=["ate"]).fit(d).single()
    record = refute(original, tests=["subset"], n_replicates=5, random_state=764321)
    assert 0 < len(record.tests[0].values) < 5
