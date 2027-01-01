"""A regimen and a difference can have the same text but need their own coordinates."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly as c
from cleverly.datasets import make_longitudinal_survival
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, DataError
from cleverly.interventions.fitted import FittedPolicy
from cleverly.interventions.incremental import Incremental
from cleverly.longitudinal import estimator as engine
from cleverly.longitudinal._summary import _row
from cleverly.longitudinal.estimator import IPSI, LTMLE, SDR
from cleverly.longitudinal.regimen import DynamicRegimen
from cleverly.validation import GaussianAdjustmentOutcome
from cleverly.validation._learner_longitudinal import _ipsi_deltas
from cleverly.validation.refute import _longitudinal_generated_target
from tests.unit import test_longitudinal_plasmode as pm
from tests.unit import test_separable_effects_law as sep

LABEL = "always vs never"
COLS = {
    "outcome": ("Y1", "Y2"),
    "treatment": ("A1", "A2"),
    "baseline": ("W1", "W2"),
    "time_varying": ((), ("L2",)),
    "censoring": ("C1", "C2"),
}
OPTS = {
    "outcome_learner": LinearRegression(),
    "pseudo_learner": LinearRegression(),
    "treatment_learner": LogisticRegression(),
    "censoring_learner": LogisticRegression(),
    "n_folds": 2,
    "learner_folds": 2,
    "random_state": 17,
    "simultaneous": False,
}


@pytest.fixture(scope="module")
def panel():
    return make_longitudinal_survival(n=140, seed=0)[0]


def _plans(label, reverse=False):
    rest = [("always", 1), (label, (1, 0))]
    return {"never": 0, **dict(reversed(rest) if reverse else rest)}


def _reject(call, *args, key=LABEL, **kwargs):
    with pytest.raises(DataError) as error:
        call(*args, **kwargs)
    assert error.value.refusal.reason == "invalid_declaration"
    assert f"rmst_regimen[{key} @ t=2]" in str(error.value)
    for side in key.split(" vs ", 1):
        assert repr(side) in str(error.value)


@pytest.mark.parametrize("reverse", [False, True])
def test_before_learning(panel, reverse):
    plans = _plans(LABEL, reverse)
    study = c.CausalStudy(panel, design=c.LongitudinalTreatment(**COLS))
    data = LTMLE(_plans("switch"), **OPTS).fit(panel, **COLS).data
    with (
        patch.object(LinearRegression, "fit") as linear,
        patch.object(LogisticRegression, "fit") as logistic,
    ):
        for cls in (LTMLE, SDR):
            model = cls(
                plans, reference="never" if reverse else None, restricted_horizons=(2, 3), **OPTS
            )
            for run in (model._planned_fits, model.fit):
                _reject(run, panel, **COLS)
                _reject(run, panel.dropna().assign(Y1=0, Y2=0), **COLS)
            for run in (model._planned_refit, model.refit, model._preflight_policies):
                _reject(run, data)
        for target in (c.RegimeMean, c.RegimeContrast):
            question = target(plans, reference="never", restricted_horizons=(2,))
            for run in (study.planned_fits, study.estimate):
                _reject(run, question, **OPTS)
        linear.assert_not_called()
        logistic.assert_not_called()


def test_explicit_nonfirst_reference(panel):
    model = SDR(_plans("never vs always"), reference="always", restricted_horizons=(2,), **OPTS)
    for run in (model.fit, model._planned_fits):
        _reject(run, panel, key="never vs always", **COLS)


def test_separable_and_causes():
    data = sep._data()
    model = sep._ltmle(
        regimens={"never": 0, "always": 1, LABEL: sep.SEPARABLE}, restricted_horizons=(2,)
    )
    for run in (model._planned_fits, model.fit):
        _reject(run, data)
    for model, panel in (
        (sep._ltmle(regimens={1: 0, "1": sep.SEPARABLE}), data),
        (sep._ltmle(regimens={"never": 0}), replace(data, cause_labels=("event", "event"))),
    ):
        for run in (model._planned_fits, model.fit):
            with pytest.raises(DataError, match="Duplicate parameter"):
                run(panel)


def _never_fit(*args, **kwargs):
    pytest.fail("fitted a policy before checking report names")


@pytest.mark.parametrize("reference", ["always", "never"])
def test_final_fold_label(panel, reference):
    fitted = FittedPolicy("node", fit=_never_fit, target="fold_average")
    key = "always vs never, fold average"
    plans = {"never": 0, "always": 1}
    plans[reference] = DynamicRegimen(reference, (fitted, fitted))
    if reference == "always":
        key = "always, fold average vs never"
    plans[key] = (1, 0)
    model = LTMLE(plans, reference="never", restricted_horizons=(2,), **OPTS)
    for run in (model._planned_fits, model.fit):
        _reject(run, panel, key=key, **COLS)


@pytest.mark.parametrize(
    ("label", "ref"),
    [
        ("never vs always", "never"),
        (LABEL, "always"),
        ("never vs never", "never"),
        ("always vs Never", "never"),
        ("switch vs usual", "never"),
    ],
)
def test_unique_restricted_names(panel, label, ref):
    model = LTMLE(_plans(label), reference=ref, restricted_horizons=(2,), **OPTS)
    model._planned_fits(panel, **COLS)
    assert len(model.fit(panel, **COLS).restricted_index) == 10


@pytest.mark.parametrize("reverse", [False, True])
def test_without_restrictions(panel, reverse):
    plans = _plans(LABEL, reverse)
    raw = LTMLE(plans, **OPTS).fit(panel, **COLS)
    study = c.CausalStudy(panel, design=c.LongitudinalTreatment(**COLS))
    for target, side, ref in ((c.RegimeMean, LABEL, None), (c.RegimeContrast, "always", "never")):
        result = study.estimate(target(plans, reference="never"), **OPTS)
        assert sum(key[0] == LABEL for key in result.parameter_index.values()) == 2
        for alias, key in result.parameter_keys.items():
            if result.parameter_index[alias][0] == LABEL:
                assert (key.regimen, key.reference) == (side, ref)
                assert _row(alias, raw)[1:3] == (side, ref)
    with pytest.raises(CapabilityError):
        result.rmst(LABEL, 2)
    assert raw.rmst(LABEL, 2).psi != raw.rmst("always", 2, versus="never").psi


@pytest.mark.parametrize("bootstrap", [False, True])
def test_safe_rename(panel, bootstrap):
    frame = panel.assign(
        w=(np.arange(len(panel)) % 7 != 0).astype(float), group=np.arange(len(panel)) // 2
    )
    settings = {"n_bootstrap": 5} if bootstrap else {"repeats": 2, "simultaneous": True}

    def fit(label):
        model = LTMLE(_plans(label), restricted_horizons=(2, 3), **(OPTS | settings))
        return model.fit(frame, **COLS, **({} if bootstrap else {"id": "group", "weights": "w"}))

    clean = fit("switch")
    saved = loads(dumps(fit("switch vs usual")))
    assert len(saved.restricted_index) == 20
    for alias, expected in clean.estimates.items():
        name = alias.replace("switch", "switch vs usual")
        actual = saved.estimates[name]
        assert (
            actual.psi,
            actual.plugin_std_error,
            actual.plugin_interval,
            actual.support.label,
            actual.inference,
        ) == (
            expected.psi,
            expected.plugin_std_error,
            expected.plugin_interval,
            expected.support.label,
            expected.inference,
        )
        np.testing.assert_array_equal(actual.influence_curve, expected.influence_curve)
        if bootstrap:
            np.testing.assert_array_equal(saved.bootstrap.draws[name], clean.bootstrap.draws[alias])
        else:
            if alias not in clean.restricted_index:
                assert saved.simultaneous.bands[name] == clean.simultaneous.bands[alias]
            else:
                assert name not in saved.simultaneous.bands
            for draw in saved._repeats:
                assert name in draw.estimates
    if not bootstrap:
        draw = saved._repeats[0]
        replay = engine._refit_bound(saved, draw, saved.config.g_bounds)
        assert engine._fitted_replay_matches(saved, draw, replay)


def test_grid(panel):
    plans = _plans("switch vs usual")
    # Clustered differences use the same interval method at both spacings.
    frame = panel.assign(group=np.arange(len(panel)) // 2)
    fit = LTMLE(plans, restricted_horizons=(2, 3), **OPTS).fit(frame, id="group", **COLS)
    for t in (1, 4):
        with pytest.raises(DataError):
            LTMLE(plans, restricted_horizons=(t,), **OPTS)._planned_fits(panel, **COLS)
    scaled = LTMLE(plans, restricted_horizons=(14,), **OPTS).fit(
        replace(fit.data, time_grid=(7.0, 14.0))
    )
    for name in scaled.restricted_index:
        a, b = fit.estimates[name], scaled.estimates[name]
        np.testing.assert_allclose(
            [b.psi, *b.plugin_interval],
            7 * np.array([a.psi, *a.plugin_interval]),
            atol=1e-10,
            rtol=0,
        )


@pytest.mark.parametrize("label", ["switch", LABEL, "switch vs usual"])
def test_generated_truth(label):
    model = pm._ltmle(_plans(label))
    model.reference = "never"
    result = model.fit(
        pm._binary_panel(),
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W"],
        time_varying=[[], ["L2"]],
        censoring=["C1", "C2"],
    )
    for route in ("plasmode", "simulated_outcome"):
        for alias, truth in (
            (f"ey_regimen[{label}]", 1),
            (f"ate_regimen[{label} vs never]", 1),
            ("ate_regimen[always vs never]", 2),
        ):
            target = _longitudinal_generated_target(
                result, alias, GaussianAdjustmentOutcome(effect=1.0), route
            )
            assert target.truth == pytest.approx(truth, abs=1e-10)


def test_ipsi(panel):
    label = "up vs natural"
    result = IPSI(
        {"natural": Incremental(1.0), "up": Incremental(2.0), label: Incremental(0.5)},
        reference="natural",
        **OPTS,
    ).fit(panel, **COLS)
    assert sum(key[0] == label for key in result.parameter_index.values()) == 4
    for name, (text, _, _) in result.parameter_index.items():
        if text == label:
            assert _ipsi_deltas(result, name) == (
                (0.5,) if result.estimates[name].scale == "level" else (2.0, 1.0)
            )


def test_tuned_before_fit():
    from cleverly.interventions.policy import Shift
    from tests.unit import test_mtp_tuned_caps as tuned

    key = "up, fold average vs natural"
    plans = {name: DynamicRegimen(name, (Shift(0.0, cap=None),) * 2) for name in ("natural", key)}
    plans["up"] = tuned._regimen("fold_average", label="up")
    model = LTMLE(
        plans,
        reference="natural",
        restricted_horizons=(2,),
        **tuned._settings(n_folds=2, q_bounds=None),
    )
    frame = tuned.lawq.sample(1500, 11).assign(Y1=0, Y2=0)
    cols = tuned.COLUMNS | {"outcome": ("Y1", "Y2")}
    with patch("cleverly.longitudinal.regimen.fit_tuner") as tuner:
        for run in (model._planned_fits, model.fit):
            _reject(run, frame, key=key, **cols)
        tuner.assert_not_called()


def test_structural_reference():
    from cleverly._summary.vocabulary import STRUCTURAL_MEANINGS
    from cleverly.longitudinal._structural_summary import structural_meaning
    from tests.unit import test_structural_nested_mean as sn

    plans = {"a": [0, 0], "b vs c": [1, 0], "a vs b": [0, 1], "c": [1, 1]}
    fit = sn.snmm(sn._simulated(), regimens=plans, reference="c", n_folds=5, **sn.GLMS, **sn.SIM)
    assert structural_meaning(fit, "ate_regimen[a vs b vs c]") == STRUCTURAL_MEANINGS[
        "contrast"
    ].format(Y="Y", d="a vs b", r="c")


def test_risk_lookup(panel):
    from cleverly.sensitivity.evalue import _survival_risks

    result = LTMLE(_plans(LABEL), **OPTS).fit(panel, **COLS)
    risks = _survival_risks(result).risks
    assert set(risks) == {
        name for name, estimate in result.estimates.items() if estimate.scale == "level"
    }


def test_plot_selection_uses_the_fitted_reference(panel):
    plans = {"a": 0, "b vs c": 1, "a vs b": (1, 0), "c": (0, 1)}
    question = c.RegimeContrast(plans, reference="c")
    study = c.CausalStudy(panel, design=c.LongitudinalTreatment(**COLS))
    result = study.estimate(question, **OPTS)
    with pytest.raises(ValueError, match="selects no contrast"):
        result.plot(regimens=["a", "b vs c"])
