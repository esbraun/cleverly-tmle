"""Support of the categorical part of a mixed treatment."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from cleverly.exceptions import DataError
from cleverly.interventions import JointPolicy, ModifiedPolicy
from cleverly.longitudinal import LTMLE, DynamicRegimen


def one(a, h):
    return np.ones(len(a))


def both(fn=one):
    change = ModifiedPolicy("one", apply=fn, policy_kind="known")
    return JointPolicy("both", components={"A": change, "B": change}, policy_kind="known")


def sample(count):
    rng = np.random.default_rng(74360814)
    a, b = np.array([(0, 0), (0, 1), (1, 0)] * 160 + [(1, 1)] * max(count, 0)).T
    w, d = rng.normal(size=(2, len(a)))
    f = pd.DataFrame({"A": a, "B": b, "D": d, "W": w, "Y": rng.binomial(1, 0.5, len(a)), "wt": 1})
    if count < 0:
        f = pd.concat([f, f.iloc[:8].assign(A=1, B=1, wt=0)], ignore_index=True)
    return f


def evaluate(f, policy, panel, ratio, n_folds=1, **kw):
    lr = LogisticRegression(max_iter=500)
    settings = dict(
        outcome_learner=lr,
        treatment_learner=lr,
        ratio=ratio,
        simultaneous=False,
        random_state=74360815,
        **kw,
    )
    cols = {"weights": "wt", "outcome": "Y", "continuous_treatment": ["D"]}
    node = ["A", "B", "D"]
    if panel:
        return LTMLE({"p": DynamicRegimen("p", (policy,))}, n_folds=n_folds, **settings).fit(
            f, baseline=["W"], time_varying=[[]], treatment=[node], **cols
        )
    return (
        TMLE(policies=[policy], cross_fit=False, **settings)
        .fit(f, covariates=["W"], treatment=node, **cols)
        .single()
    )


@pytest.mark.parametrize("panel", [False, True])
@pytest.mark.parametrize("ratio", ["classifier", "density"])
@pytest.mark.parametrize("count", [0, -1])
def test_before_learning(monkeypatch, panel, ratio, count):
    def fail(*args, **kw):
        pytest.fail("learner started")

    monkeypatch.setattr(LogisticRegression, "fit", fail)
    with pytest.raises(DataError, match="combination"):
        evaluate(sample(count), both(), panel, ratio)


@pytest.mark.parametrize("panel", [False, True])
@pytest.mark.parametrize("ratio", ["classifier", "density"])
def test_one_holder(panel, ratio):
    assert evaluate(sample(1), both(), panel, ratio).estimates


def marked(a, h):
    return np.where(h["W"] > 20, 1, a)


@pytest.mark.parametrize("panel", [False, True])
def test_conditional_request(panel):
    f = sample(-1)
    f.loc[f.wt == 0, "W"] = 21
    assert evaluate(f, both(marked), panel, "classifier").estimates
    f.loc[0, "W"] = 21
    with pytest.raises(DataError, match="combination"):
        evaluate(f, both(marked), panel, "classifier")


@pytest.mark.parametrize("panel", [False, True])
def test_random_request(panel):
    from cleverly.interventions import Randomizer, Shift

    f = sample(0)
    dose = {"D": Shift(0.1, cap=1.0)}
    policy = JointPolicy("dose", components=dose, policy_kind="known")
    assert evaluate(f, policy, panel, "classifier").estimates
    random = JointPolicy(
        "mix",
        components={"draw": both().components, "dose": dose},
        randomizer=Randomizer(("draw", "dose"), (0.01, 0.99)),
        policy_kind="known",
    )
    with pytest.raises(DataError, match="combination"):
        evaluate(f, random, panel, "classifier")


def test_inactive_rows_and_branches():
    from cleverly.interventions.policy import JointComponent, check_required_cells

    items = [JointComponent(c, (0, 1)) for c in "AB"]
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    mask = np.array([True, True, True, False])
    y = x.copy()
    y[0] = 1

    def check(active):
        check_required_cells(
            items, x, [(0.0, np.ones_like(x)), (1.0, y)], mask, np.ones(4), "point", requests=active
        )

    check(~mask)
    check(np.array([False, True, True, True]))
    with pytest.raises(DataError, match="combination"):
        check(mask)


@pytest.mark.parametrize("panel", [False, True])
def test_cell_labels(panel):
    with pytest.raises(DataError) as exc:
        evaluate(sample(-1), both(), panel, "density")
    text = str(exc.value)
    assert "A=1, B=1" in text and "both" in text
    if panel:
        assert "time 1" in text


def test_several_cell_labels():
    from cleverly.interventions.policy import JointComponent, check_required_cells

    items = [
        JointComponent("dose"),
        JointComponent("group", ("low", "high")),
        JointComponent("day", ("Mon", "Tue", "Wed", "Thu")),
    ]
    x = np.zeros((8, 3))
    y = np.column_stack([np.arange(8), np.arange(8) // 4, np.arange(8) % 4])
    with pytest.raises(DataError) as exc:
        check_required_cells(items, x, [(1.0, y)], np.ones(8, bool), np.ones(8), "week")
    text = str(exc.value)
    assert "group=low, day=Tue" in text and "group=low, day=Thu" in text
    assert "4 more" in text and "dose=" not in text


def test_sampled_cells_every_split():
    """A fit of two splits keeps the recipe that the sample check reads."""
    from cleverly.validation._sampled_refute import check_sample

    f = sample(30)
    z = evaluate(f, both(), True, "classifier", n_folds=2, repeats=2)
    assert check_sample(z, np.arange(len(f))) == ()
    with pytest.raises(DataError, match="A=1, B=1"):
        check_sample(z, np.flatnonzero((f.A == 0) | (f.B == 0)))
