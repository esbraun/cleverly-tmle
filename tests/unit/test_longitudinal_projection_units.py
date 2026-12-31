"""Longitudinal projections keep the declared units through pre-node targeting."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cleverly.longitudinal import blip
from cleverly.validation.refute import _longitudinal_msm_reference

from . import test_blip_projection_exact as exact

UNITS = [(310, 0.5), (1950, 10), (2015, 3), (0, 1e12), (0, 1e-12)]
COEFFICIENT = 1e-8
CURVE = 1e-7


@pytest.mark.parametrize("copies", [1, 2, 3])
@pytest.mark.parametrize("node", [3, 1])
def test_blip_units(monkeypatch, node, copies):
    law = exact.laws.law_q() if node == 3 else exact.laws.law_p()
    law = replace(law, features={node: law.features[node]})
    original = blip._phi
    ref = exact.fit(law, copies=copies)
    for m, s in [*UNITS, (315, -0.75)]:

        def recode(*args, m=m, s=s):
            x = original(*args)
            x[:, 1] = m + s * x[:, 1]
            return x

        monkeypatch.setattr(blip, "_phi", recode)
        fit = exact.fit(law, copies=copies)
        transform = np.array([[1, m], [0, s]])
        assert (fit.prefix_fits[0] is None) == (node == 1)
        np.testing.assert_allclose(
            transform @ exact.reported(fit, node), exact.truth(law, node), rtol=0, atol=COEFFICIENT
        )
        # Rounding in the recoded solve grows with the curve, which reaches 37 here.
        curve = exact.curves(ref, node)
        np.testing.assert_allclose(
            exact.curves(fit, node) @ transform.T,
            curve,
            rtol=0,
            atol=1e-8 * max(1, np.max(abs(curve))),
        )


def _reference_projection(law, node):
    """Weighted least squares of the reference mean on the enumerated histories."""
    table = exact.laws._Table(law, exact.laws.probabilities(law))
    histories = exact.laws.history_law(table, node)
    root = np.sqrt([mass * law.weight(h) for h, mass in histories])
    phi = np.array([law.phi(node, h) for h, _ in histories])
    mean = np.array([exact.laws.mu(table, node, h, law.reference) for h, _ in histories])
    return np.linalg.lstsq(root[:, None] * phi, root * mean, rcond=None)[0]


@pytest.mark.parametrize("node", [3, 1])
def test_blip_regressions_are_refined(monkeypatch, node):
    law = exact.laws.law_q() if node == 3 else exact.laws.law_p()
    law = replace(law, features={node: law.features[node]})
    original = blip._phi
    reference = _reference_projection(law, node)

    def recode(*args):
        x = original(*args)
        x[:, 1] += 8000
        return x

    monkeypatch.setattr(blip, "_phi", recode)
    transform = np.array([[1, 8000], [0, 1]])

    def gap():
        fit = exact.fit(law)
        alpha = transform @ fit.reference_projection[0][:, 0] - reference
        beta = transform @ exact.reported(fit, node) - exact.truth(law, node)
        # Only a node without a pre-node stage solves its effects from the observed rows.
        return np.max(abs(alpha)), np.max(abs(beta)) if node == 1 else 0

    # Refined errors are near 1e-12. Without refinement they are 2e-9 to 6e-8, by machine.
    floor = 1e-10
    assert max(gap()) < floor
    monkeypatch.setattr(blip, "_refine_projection", lambda *args: None)
    alpha, beta = gap()
    assert alpha > floor and (node == 3 or beta > floor)


@pytest.mark.parametrize("s", [1.0, 1e12, 1e-12])
def test_longitudinal_reference(s):
    rng = np.random.default_rng(1)
    n = 500
    z = rng.normal(size=n)
    w = rng.uniform(0.5, 2, n)
    x = np.stack([np.column_stack((np.ones(n), np.full(n, k), s * z)) for k in (0, 1)], axis=1)
    model = SimpleNamespace(
        link="identity",
        terms=("1", "always", "V"),
        design=x,
        weights=np.ones((n, 2)),
        cells=[SimpleNamespace(horizon=2)] * 2,
    )
    result = SimpleNamespace(
        msm_fits=[SimpleNamespace(model=model, cause=None)], data=SimpleNamespace(weights=w)
    )
    refs = [_longitudinal_msm_reference(result, f"msm_regimen[{t}]") for t in model.terms]
    assert [r.exact for r in refs] == [False, True, False]
    assert all(r.value == 0 if r.exact else np.isnan(r.value) for r in refs)


@pytest.mark.parametrize("route", ["regimen", "hazard", "competing"])
def test_longitudinal_units(route):
    from cleverly.msm import MSM

    from . import test_hazard_msm as hazard
    from . import test_longitudinal_msm as regimen

    if route == "regimen":
        model = MSM(design=regimen.dose_design, terms=("1", "t"), design_kind="known")
        ref = regimen.fitted_regimens(msm=model)
    else:
        model = hazard._msm(False, weighted=route == "competing")
        law = hazard.COMPETING if route == "competing" else hazard.LAW
        ref = hazard._fit(law, model)
    for m, s in UNITS:

        def recode(*args, m=m, s=s):
            x = model.design(*args)
            x[:, 1] = m + s * x[:, 1]
            return x

        scaled = replace(model, design=recode)
        fit = (
            regimen.fitted_regimens(msm=scaled) if route == "regimen" else hazard._fit(law, scaled)
        )
        for original, actual in zip(ref.msm_fits, fit.msm_fits, strict=True):
            transform = np.eye(len(actual.beta))
            transform[0, 1] = m
            transform[1, 1] = s
            np.testing.assert_allclose(
                transform @ actual.beta, original.beta, rtol=0, atol=COEFFICIENT
            )
            curves = actual.influence_curves @ transform.T
            np.testing.assert_allclose(
                curves,
                original.influence_curves,
                rtol=0,
                atol=CURVE if route == "regimen" else 1e-6,
            )
            if route == "hazard":
                np.testing.assert_allclose(
                    curves[law.first_row_of()], hazard._exact_eif(law, model), rtol=0, atol=1e-6
                )


def test_restoration_uses_the_construction_masks(monkeypatch):
    from cleverly.longitudinal._prefix import PrefixFit

    rows = np.array([True, False, False])
    risk = np.array([True, True, False])
    monkeypatch.setattr(blip, "_at_risk", lambda data, time: risk)
    factors = np.array([2.0, 3.0, 4.0, 6.0, 9.0])
    constant = np.arange(5) == 2
    values = np.full((3, 5), 0.5)
    stage = PrefixFit(
        time=2,
        components=tuple("abcde"),
        target=values,
        means=values[0],
        curve=values,
        initial=(values,),
        targeted=(values,),
        nodes=(None,),
        lower=-values[0],
        upper=values[0],
        constant=constant,
        clipped_shares=values[:1],
        fold_initial=(values[None],),
        learner_diagnostics=((),),
    )
    restored = blip._restore_prefix(stage, None, rows, factors)
    np.testing.assert_array_equal(
        restored.target, np.where(rows[:, None], values * factors, values)
    )
    np.testing.assert_array_equal(
        restored.targeted[0], np.where(risk[:, None] | constant, values * factors, values)
    )
    for field in ("means", "curve", "lower", "upper", "initial", "fold_initial"):
        np.testing.assert_array_equal(
            getattr(restored, field), np.asarray(getattr(stage, field)) * factors
        )
    for field in ("nodes", "constant", "clipped_shares", "learner_diagnostics"):
        assert getattr(restored, field) is getattr(stage, field)


@pytest.mark.parametrize("multiple", ["levels", "slots"])
def test_multiple_blocks(monkeypatch, multiple, first_order_projection):
    law = exact.laws.law_k() if multiple == "levels" else exact.laws.law_r(pre_censoring=True)
    law = replace(law, features={2: law.features[2]})
    from . import test_blip_projection_curve as curve

    settings = curve._settings("Rq" if multiple == "slots" else "K")
    ref = exact.fit(law, **settings)
    original = blip._phi

    def recode(*args):
        x = original(*args)
        x[:, 1] *= 1e-12
        return x

    monkeypatch.setattr(blip, "_phi", recode)
    result = exact.fit(law, **settings)
    factors = np.ones(len(exact.reported(ref, 2)))
    p = result.config.nodes[0].p
    assert factors.size > p
    factors[1::p] = 1e-12
    np.testing.assert_allclose(
        factors * exact.reported(result, 2), exact.reported(ref, 2), atol=COEFFICIENT, rtol=0
    )
    np.testing.assert_allclose(
        factors * exact.curves(result, 2), exact.curves(ref, 2), atol=CURVE, rtol=0
    )


def test_declared_feature():
    from . import test_blip_projection_refusals as declarations

    data = declarations._frame(censoring=True)
    data["L2"] = 310 + 0.5 * data["L2"]
    fit = declarations._estimator(nodes=[2], features={2: ["L2"]}).fit(
        data, censoring=["C1", "C2"], **declarations.COLUMNS
    )
    assert fit.prefix_fits[0] is not None
    assert np.isfinite(exact.reported(fit, 2)).all()


def test_only_estimated_matrix_needs_scaling(monkeypatch):
    law = exact.laws.law_q()
    law = replace(law, features={3: law.features[3]})
    original = blip.target_prefix

    def rescaled(*args, **kwargs):
        stage = original(*args, **kwargs)
        factors = np.array([1, 1e6, 1, 1e6, 1e12])
        return replace(stage, means=stage.means * factors, curve=stage.curve * factors)

    monkeypatch.setattr(blip, "target_prefix", rescaled)
    result = exact.fit(law)
    np.testing.assert_allclose(
        exact.reported(result, 3) * [1, 1e6], exact.truth(law, 3), rtol=0, atol=COEFFICIENT
    )


def test_fold_training_with_fixed_scale(monkeypatch):
    from . import test_blip_projection_stack as stack

    table = exact.laws.frame(exact.laws.law_q(), copies=3)
    original = blip._phi

    def recode(*args):
        x = original(*args)
        x[:, 1] *= 1e-12
        return x

    monkeypatch.setattr(blip, "_phi", recode)
    first = stack._q_fit(table)
    changed = table.copy()
    held = changed["fold"] == 0
    changed.loc[held, "Y"] = 1 - changed.loc[held, "Y"]
    other = stack._q_fit(changed)
    for left, right in zip(
        first.prefix_fits[-1].fold_initial, other.prefix_fits[-1].fold_initial, strict=True
    ):
        np.testing.assert_array_equal(left[0, ~held], right[0, ~held])


@pytest.mark.parametrize("route", ["SDR", "IPSI", "LTMLE"])
def test_sequential_units(monkeypatch, route):
    from . import test_replicate_projection_fits as rep

    ref = rep.ROUTES[route](rep.THIN)
    original = rep.dosed

    def recode(*args):
        x = original(*args)
        x[:, 2] *= 1e-12
        return x

    monkeypatch.setattr(rep, "dosed", recode)
    fit = rep.ROUTES[route](rep.THIN)
    for name, e in ref.estimates.items():
        actual = fit.estimates[name]
        factor = 1e-12 if rep._of_level(name) else 1
        assert e.inference == actual.inference and actual.deciding
        np.testing.assert_allclose(
            factor * np.r_[actual.psi, actual.ci], np.r_[e.psi, e.ci], atol=COEFFICIENT, rtol=0
        )
        np.testing.assert_allclose(
            factor * actual.influence_curve, e.influence_curve, atol=CURVE, rtol=0
        )


def test_horizon_cancellation():
    from cleverly.longitudinal.estimator import CAUSE_INFIX

    model = SimpleNamespace(
        link="identity",
        terms=("1", "time"),
        design=np.array([[[1.0, -1.0], [1.0, 1.0]]]),
        weights=np.ones((1, 2)),
        cells=[SimpleNamespace(horizon=k) for k in (1, 2)],
    )
    result = SimpleNamespace(
        msm_fits=[SimpleNamespace(model=model, cause="death")],
        data=SimpleNamespace(weights=np.ones(1)),
    )
    assert _longitudinal_msm_reference(result, "msm_regimen[time]") is None
    name = f"msm_regimen[time{CAUSE_INFIX}death]"
    ref = _longitudinal_msm_reference(result, name)
    assert np.isnan(ref.value) and not ref.exact
    model.cells[1].horizon = 1
    assert _longitudinal_msm_reference(result, name).exact
