"""Each declared coordinate owns a separate result, before any learner runs."""

from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._refusal import RefusalReason
from cleverly.estimators import TMLE, AdaptiveIPTW
from cleverly.exceptions import DataError
from cleverly.interventions import Static
from cleverly.longitudinal.blip import BlipProjection
from cleverly.longitudinal.structural import StructuralNestedMean
from tests.unit import test_continuous_longitudinal as panel
from tests.unit import test_continuous_survival_functionals as exact
from tests.unit import test_mediation_incremental as med


def _early(engine: Any, data: Any, key: str, **kwargs: Any) -> None:
    with patch.object(LinearRegression, "fit") as q, patch.object(LogisticRegression, "fit") as g:
        for run in (engine._planned_fits, engine.fit):
            with pytest.raises(DataError) as error:
                run(data, **kwargs)
            assert error.value.refusal.reason == RefusalReason.INVALID_DECLARATION
            assert key in str(error.value)
            q.assert_not_called()
            g.assert_not_called()


def _same(left: Any, right: Any) -> None:
    for a, b in zip(left.estimates.values(), right.estimates.values(), strict=True):
        assert a.support.label == b.support.label
        assert a.inference == b.inference
        spread = (
            ("std_error", "ci") if a.supplies_inference else ("plugin_std_error", "plugin_interval")
        )
        for field in ("psi", "influence_curve", *spread):
            np.testing.assert_allclose(getattr(a, field), getattr(b, field), rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "labels",
    [
        ("natural", "down"),
        ("down", "natural"),
        ("x", "x|natural mediator"),
        ("x|natural mediator", "x"),
    ],
)
def test_incremental_blocks(labels: tuple[str, str]) -> None:
    def model(names: tuple[str, str]) -> Any:
        return med.MediationTMLE(
            functional="incremental",
            cross_fit=False,
            random_state=17,
            interventions=tuple(
                med.Incremental(d, name=l)
                for d, l in zip(med.law_module.DELTAS, names, strict=True)
            ),
            g_bounds=1e-6,
            tol=1e-13,
            **med.oracle_learners(""),
        )

    data = med._data("no_z")
    with patch("cleverly.estimators.mediation.fit_nuisances") as fit:
        _early(
            model(labels),
            data,
            "ey_med_ipsi[natural]" if "natural" in labels else "ey_med_ipsi[x|natural mediator]",
        )
        fit.assert_not_called()
    _same(model(("up", "x|natural mediator")).fit(data), med._fit("no_z"))


@pytest.mark.parametrize("cls", [StructuralNestedMean, BlipProjection])
def test_blip_nodes(cls: Any) -> None:
    rng = np.random.default_rng(394)
    a, b = rng.integers(0, 2, (2, 500))
    x = rng.normal(size=len(a))
    df = pd.DataFrame(
        {
            "X": x,
            "A": np.where(a, "b:c", "a"),
            "A:b": np.where(b, "c", "a"),
            "Y": x + a + 3 * b + rng.normal(size=len(a)),
        }
    )
    engine = cls(
        n_folds=10,
        learner_folds=2,
        random_state=17,
        simultaneous=False,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        **(
            {"regression_learner": LinearRegression()}
            if cls == StructuralNestedMean
            else {"q_bounds": (-10.0, 14.0)}
        ),
    )
    _early(engine, df, "A:b:c:intercept", treatment=("A", "A:b"), outcome="Y", baseline=("X",))
    clean = df.rename(columns={"A:b": "B"})
    args = {"treatment": ("A", "B"), "outcome": "Y", "baseline": ("X",)}
    if cls is BlipProjection:
        with patch.object(BlipProjection, "_evaluate", side_effect=AssertionError("late check")):
            _early(engine, clean.replace("c", "reference"), "reference:intercept", **args)
    _same(engine.fit(clean, **args), engine.fit(clean.replace("b:c", "b-c"), **args))


def _frame() -> pd.DataFrame:
    r = np.random.default_rng(3)
    n = 600
    x = r.normal(size=n)
    s = r.integers(0, 2, n)
    a = r.integers(0, 2, n)
    y = (x + a + s + r.normal(size=n) > 1).astype(int)
    return pd.DataFrame({"y": y, "x": x, "S": s, "a": a})


@pytest.mark.parametrize("cls", [AdaptiveIPTW, TMLE])
def test_stratum_aliases(cls: Any) -> None:
    def model(label: str, target: str = "ey_regime") -> Any:
        kw = (
            {"outcome_learner": LogisticRegression()}
            if cls is TMLE
            else {"reduced_outcome_learner": LinearRegression()}
        )
        return cls(
            interventions=[Static(1, name="a"), Static(0, name=label)],
            estimands=(target,),
            treatment_learner=LogisticRegression(),
            cross_fit=False,
            random_state=1,
            simultaneous=False,
            **kw,
        )

    f = _frame()
    cols = {"outcome": "y", "treatment": "a", "covariates": ["x", "S"], "strata": ["S"]}
    _early(model("a][S=1"), f, "ey_regime[a][S=1]", **cols)
    _same(model("a][S=9").fit(f, **cols).single(), model("b").fit(f, **cols).single())
    with patch("cleverly.data.CausalData.stratum_label", return_value="S=both"):
        _early(model("b"), f, "ey_regime[a][S=both]", **cols)
    contrast = model("a][S=1", "ate_regime")
    fitted = contrast.fit(f, **cols).single()
    with pytest.raises(DataError, match="Duplicate parameter"):
        contrast.retarget(fitted.data, fitted.nuisance, estimands=("ey_regime",))
    with (
        patch.object(contrast, "_nuisances") as spy,
        pytest.raises(DataError, match="Duplicate parameter"),
    ):
        contrast._bootstrap_point_estimates(fitted.data, None, ("ey_regime",))
    spy.assert_not_called()


@pytest.mark.parametrize("cause", ["b, c", "b vs a, c"])
def test_exact_time_rows(cause: str) -> None:
    engine = exact.ContinuousSurvivalTMLE(
        [0.5, 1.0],
        restricted_horizons=(1.5,),
        cross_fit=False,
        random_state=0,
        causes={1: "c", 2: cause},
        arms={"a": 0, "a, b": 1},
    )
    with patch("cleverly.survival.engine._fit_propensity") as spy:
        _early(
            engine,
            exact._sample(),
            "cif_regimen[a, b, c" if cause == "b, c" else "rmtl_regimen[a, b vs a, c",
            time="time",
            event="event",
            treatment="Z",
            baseline=["X3"],
        )
        spy.assert_not_called()
    _same(exact._fit(arms=("a", "a, b"), cause_names=("c", "d")), exact._fit())


def test_panel_rows() -> None:
    df = panel.simulate_ct(300, 1)

    def model(second: str) -> Any:
        return panel.ContinuousLongitudinalTMLE(
            [10.0, 20.0],
            regimens={second: 1, "a": 0},
            reference="a",
            causes={1: "c", 2: "b, c"},
            cross_fit=False,
            random_state=0,
            **panel.COX,
        )

    with patch.object(panel.nuisance, "fit_hazard") as spy:
        _early(model("a, b"), df, "cif_regimen[a, b, c", **panel.CT_COLUMNS)
        spy.assert_not_called()
    _same(model("a-b").fit(df, **panel.CT_COLUMNS), model("other").fit(df, **panel.CT_COLUMNS))


def test_clustered_owners() -> None:
    from types import SimpleNamespace

    from cleverly.estimators._arm_leverage import regime_counts
    from cleverly.estimators._estimand_kinds import _codes_read, point_estimand_kind

    declared = ("a", "b vs c", "a vs b", "c")
    data = SimpleNamespace(arm_codes=range(4), arm_label=declared.__getitem__)
    assert _codes_read("ate[a vs b vs c]", data, {}, 1.0) == (0, 1)
    assert _codes_read("ate[a vs b vs c]", data, {}, 3.0) == (2, 3)
    assert _codes_read("ate[a vs b vs c]", data, {}, 0.0) is None

    labels = ("a", "a vs b", "b vs c", "c")
    frame = _frame()
    frame["g"] = np.arange(len(frame)) // 3
    frame["z"] = np.asarray(labels)[np.arange(len(frame)) % 4]
    cols = {"outcome": "y", "covariates": ["x"], "id": "g"}
    settings = {
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "cross_fit": False,
        "random_state": 1,
        "simultaneous": False,
    }
    clean = ("a", "aa", "bb", "c")
    renamed = frame.assign(z=np.asarray(clean)[np.arange(len(frame)) % 4])
    for ref in (1, 2, 3):
        model = TMLE(reference=labels[ref], estimands=("ate",), **settings)
        fit = model.fit(frame, treatment="z", **cols).single()
        control = TMLE(reference=clean[ref], estimands=("ate",), **settings)
        _same(fit, control.fit(renamed, treatment="z", **cols).single())
        for i, label in enumerate(labels):
            if i != ref:
                name = f"ate[{label} vs {labels[ref]}]"
                assert name in fit.estimates
                assert _codes_read(name, fit.data, {}, fit.config.reference_arm) == (i, ref)
    interventions = [
        Static(level, name=name) for level, name in zip((1, 0, 0, 1), labels, strict=True)
    ]
    model = TMLE(
        interventions=interventions, reference=labels[2], estimands=("ate_regime",), **settings
    )
    fit = model.fit(frame, treatment="a", **cols).single()
    control = TMLE(
        interventions=[
            Static(item.level, name=label) for item, label in zip(interventions, clean, strict=True)
        ],
        reference=clean[2],
        estimands=("ate_regime",),
        **settings,
    )
    _same(fit, control.fit(frame, treatment="a", **cols).single())
    name = "ate_regime[a vs b vs c]"
    assert _codes_read(
        name, fit.data, dict(zip(labels, interventions, strict=True)), fit.config.reference_arm
    ) == (1, 0)
    counts = regime_counts(fit.nuisance, fit.data, fit.config)
    assert counts is not None
    assert [piece.key for piece in counts[0][name].arms] == ["regime:a", "regime:b vs c"]
    for alias in fit.estimates:
        assert (
            point_estimand_kind(
                alias,
                estimator=model,
                data=fit.data,
                regimes=fit.nuisance.regimes,
                names=tuple(fit.estimates),
                scope=None,
            )[0]
            == "regime_contrast"
        )


def test_static_blocks() -> None:
    model = med.MediationTMLE(cross_fit=False, random_state=17, **med.oracle_learners(""))
    with (
        patch("cleverly.estimators.mediation.block_name", return_value="same"),
        patch("cleverly.estimators.mediation.fit_nuisances") as spy,
    ):
        _early(model, med._data("no_z"), "same")
        spy.assert_not_called()


@pytest.mark.parametrize("flip", [False, True])
def test_learned_sides(flip: bool) -> None:
    from cleverly.interventions import LearnedRule, NaturalCourse
    from cleverly.sensitivity.omitted_variable import axis_parameters
    from tests.unit import _learned_rule_support as rules

    known, natural = ("r vs b", "b vs r") if flip else ("b vs r", "r vs b")
    fit = rules.fit(
        learned_rule=LearnedRule(name="r"),
        interventions=[Static(1, name=known), NaturalCourse(name=natural)],
        reference="r" if flip else None,
    )
    key = "ate_learned_rule[r vs b vs r]"
    sides = axis_parameters(fit)[key]
    assert (sides.arm, sides.versus) == ((1, 0) if flip else (0, 1))
    expected = fit["ey_learned_rule[r]"].psi - fit[f"ey_known_regime[{known}]"].psi
    assert fit[key].psi == pytest.approx(-expected if flip else expected, abs=1e-10, rel=0)


def test_level_and_contrast_kinds() -> None:
    from cleverly.estimators._estimand_kinds import point_estimand_kind
    from cleverly.interventions import Incremental

    engine = TMLE(
        incremental=[Incremental(1.0, name="base"), Incremental(2.0, name="up vs label")],
        treatment_learner=LogisticRegression(),
        outcome_learner=LogisticRegression(),
        cross_fit=False,
        random_state=1,
        simultaneous=False,
    )
    result = engine.fit(_frame(), outcome="y", treatment="a", covariates=["x"]).single()
    for alias, kind in (
        ("ey_ipsi[up vs label]", "ipsi_mean"),
        ("ate_ipsi[up vs label vs base]", "ipsi_contrast"),
    ):
        assert alias in result.estimates
        assert (
            point_estimand_kind(
                alias,
                estimator=engine,
                data=result.data,
                regimes=None,
                names=tuple(result.estimates),
                scope=None,
            )[0]
            == kind
        )


def test_panel_zero_risk() -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from cleverly.survival.longitudinal_result import build_result

    result = panel._fit(panel.simulate_ct(300, 1))
    arms = ("a", "b vs a")
    engine = panel.ContinuousLongitudinalTMLE([10.0], regimens={"a": 0, "b vs a": 1})
    record = replace(
        result.record, regimes=arms, initial_psi=(0.0, 0.1), past_cap_share=((0.0,), (0.0,))
    )
    fit = SimpleNamespace(
        est=engine, data=result.data, causes={1: "event"}, seed=0, folds=np.zeros(result.n)
    )
    out = build_result(
        fit,
        [np.array([0.0]), np.array([0.1])],
        [np.zeros((result.n, 1)), np.ones((result.n, 1))],
        record,
        jump_bounded=False,
    )
    assert out["ate_regimen[b vs a vs a @ t=10]"].psi == pytest.approx(0.1)
    assert "rr_regimen[b vs a vs a @ t=10]" not in out.estimates


def test_panel_contrasts() -> None:
    # Every risk has a different name. Only comparisons with z collide.
    model = panel.ContinuousLongitudinalTMLE(
        [10.0, 20.0],
        regimens={"a": 0, "a vs z, b": 1, "z": 0},
        reference="z",
        causes={1: "c", 2: "b vs z, c"},
        cross_fit=False,
        random_state=0,
        **panel.COX,
    )
    with patch.object(panel.nuisance, "fit_hazard") as spy:
        _early(
            model, panel.simulate_ct(300, 1), "ate_regimen[a vs z, b vs z, c", **panel.CT_COLUMNS
        )
        spy.assert_not_called()
