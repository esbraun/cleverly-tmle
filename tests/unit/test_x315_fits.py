"""Independent integrations and adversarial controls. No sampled data or fitting."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, roots_hermitenorm, softmax

from tests.diagnostics.x315_block_noise.fits_laws import population
from tests.studies import _case_control_known_prevalence_law as cc
from tests.studies import _two_phase_tmle_law as cohort
from tests.studies import multi_arm_common as common
from tests.studies import omitted_variable_bound_plugin as ovb


def _normal(n: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, w = roots_hermitenorm(n)
    return nodes, w / math.sqrt(2 * math.pi)


def _binary(law: int, n: int) -> np.ndarray:
    z, w = _normal(n)
    x = np.tile(z, 2)
    b = np.repeat([0.0, 1.0], n)
    if law == 3:
        mass = np.tile(0.5 * w, 2)
        g = expit(-0.2 + 0.5 * x + 0.6 * b)
        eta = -2.8654690049 + 0.7 * x + 0.8 * b
        effect = 0.8
    else:
        mass = np.concatenate([0.6 * w, 0.4 * w])
        g = expit(-0.3 + 0.5 * x + 0.5 * b)
        eta = -3.7774692177 + 1.2 * x + 0.6 * b
        effect = 1.2
    p = np.column_stack([1 - g, g])
    means = expit(eta[:, None] + np.array([0, effect]))
    cases = mass @ (p * means)
    if law == 3:
        controls = (mass * expit(-1.1518330349 + 0.8 * x)) @ (p * (1 - means))
        counts = 4000 * np.array([controls, cases])
        np.testing.assert_allclose(counts.sum(axis=1), [850, 600], rtol=1e-10)
        assert mass @ (means[:, 1] - means[:, 0]) == pytest.approx(cohort.CASE_TRUTH, abs=5e-11)
    else:
        assert cases.sum() == pytest.approx(0.10, abs=1e-11)
        controls = mass @ (p * (1 - means))
        counts = np.array([(2000 if law == 1 else 6000) * controls / 0.9, 2000 * cases / 0.1])
        np.testing.assert_allclose(
            mass @ means, [cc.TRUTH["ey0"], cc.TRUTH["ey1"]], atol=6e-11, rtol=0
        )
    return counts


def _multi(n: int) -> np.ndarray:
    z, w = _normal(n)
    x, y, v = np.meshgrid(z, z, z, indexing="ij")
    mass = w[:, None, None] * w[None, :, None] * w[None, None, :]
    logits = np.stack([np.zeros_like(x), 0.25 * x - 0.15 * y, -0.15 * x + 0.25 * y], axis=-1)
    p = softmax(logits, axis=-1)
    assert common.law().labels == ("low", "medium", "high")
    q = expit((-0.5 + 0.6 * x - 0.3 * y + 0.2 * v)[..., None] + 0.6 * np.array([1, 2, 0]))
    counts = 1500 * np.array([(mass[..., None] * p * r).sum(axis=(0, 1, 2)) for r in (1 - q, q)])
    np.testing.assert_allclose(
        counts.sum(axis=0), [487.68717, 506.15642, 506.15642], atol=5e-6, rtol=0
    )
    return counts


def _continuous(n: int) -> np.ndarray:
    z, w = _normal(n)
    share = float(w @ expit(-1.5 + math.sqrt(0.14) * z))
    assert 1000 * share == pytest.approx(189, abs=1)
    # E[g/(1-g)] and E[(1-g)/g] are log-normal moments.
    odds, inv = math.exp(-1.5 + 0.07), math.exp(1.5 + 0.07)
    truths = ovb.truths("binary_unbalanced")
    for token, nu in {
        "ate": 2 + odds + inv,
        "att": odds / share**2,
        "atc": inv / (1 - share) ** 2,
    }.items():
        for end, sign in (("lower", -1), ("upper", 1)):
            assert truths[ovb.estimand_key(token, end)] == pytest.approx(
                1.5 + sign * math.sqrt(0.5 * nu), abs=1e-11
            )
    return 1000 * np.array([1 - share, share])


@pytest.mark.parametrize("law", [1, 2, 3, 4, 5])
def test_expected_measured_cells(law: int) -> None:
    def integrate(n: int) -> np.ndarray:
        if law == 4:
            return _multi(n)
        return _continuous(n) if law == 5 else _binary(law, n)

    order = 16 if law == 4 else 80
    counts = integrate(order)
    np.testing.assert_allclose(counts, integrate(2 * order), rtol=1e-10, atol=1e-10)
    assert counts.min() > 20


@pytest.mark.parametrize("law", [1, 2, 3])
def test_bayes_and_unmeasured(law: int) -> None:
    f = pd.DataFrame({"C": [1, 1, 0], "W1": [0.2, 0.2, 0.2], "W2": [1.0, 1.0, 0.0], "Y": [0, 1, 1]})
    s = population(law, f, {})
    assert s.q[0, 1] < s.p[0, 1] < s.q[1, 1]
    np.testing.assert_allclose(
        s.q[:2, 1] / s.q[:2, 0],
        s.p[:2, 1]
        / s.p[:2, 0]
        * np.array(
            [(1 - s.outcome[0, 1]) / (1 - s.outcome[0, 0]), s.outcome[1, 1] / s.outcome[1, 0]]
        ),
    )
    for a in (s.p, s.q, s.outcome):
        assert np.isnan(a[2]).all() == (law == 3)


def test_population_column_order() -> None:
    s = population(4, pd.DataFrame({"W1": [1.0], "W2": [-1.0], "W3": [0.0]}), {})
    np.testing.assert_allclose(s.p[0], softmax([-0.4, 0, 0.4]))
    np.testing.assert_allclose(s.outcome[0], expit([0.4, 1.0, 1.6]))
    np.testing.assert_array_equal(s.p, s.q)


def test_inference_scale_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.inference import make_estimate
    from tests.diagnostics.x315_block_noise import fits_readings as readings

    curve = np.array([-0.3, 0.2, -0.2, 0.3])
    estimate = make_estimate(
        "rr", 2.0, curve, n=4, rule_widened=False, scale="ratio", log_psi=math.log(2.0)
    )
    row = readings.reading(estimate, 2.0)
    assert row["estimate"] == math.log(2.0)
    assert row["se"] == pytest.approx(np.std(curve, ddof=1) / 2)
    monkeypatch.setattr(
        readings, "reported_inference", lambda e: (e.psi * e.plugin_std_error, *e.plugin_interval)
    )
    with pytest.raises(ValueError, match="inference scale"):
        readings.reading(estimate, 2.0)


def test_bound_refusal_keeps_both_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.exceptions import DataError
    from tests.diagnostics.x315_block_noise.fits_readings import bounds

    def refuse(result: object, scenario: str, token: str) -> None:
        raise DataError(f"the plug-in bound of {token!r} refused: truncation_active")

    monkeypatch.setattr(ovb, "parameter_rows", refuse)
    rows = bounds(None, {}, "atc", {})
    assert set(rows) == {"atc_lower", "atc_upper"}
    assert all(v["refusal"] == "truncation_active" and v["se"] is None for v in rows.values())

    def unknown(*args: object) -> None:
        raise DataError("new refusal")

    monkeypatch.setattr(ovb, "parameter_rows", unknown)
    with pytest.raises(DataError, match="new refusal"):
        bounds(None, {}, "atc", {})


def test_wrong_weights_and_first_pass_mutations() -> None:
    from tests.diagnostics.x315_block_noise.fits import check_invariants, check_weights

    frame = pd.DataFrame(
        {"C": [1, 1, 0], "W1": [0.0, 1.0, 2.0], "W2": [0.0, 1.0, np.nan], "Y": [1, 0, 0]}
    )
    sample = population(3, frame, {})
    pi = np.array([1.0, 0.5, 0.5])
    check_weights(sample, np.array([1.0, 2.0, 0.0]), pi)
    with pytest.raises(AssertionError):
        check_weights(sample, np.array([1.0, 0.0, 2.0]), pi)
    with pytest.raises(AssertionError, match="normalized design weights"):
        check_weights(sample, np.array([1.5, 1.5, 0.0]), pi)
    first = {"first_curve/ate": np.array([1.0, -2.0, 1.0]), "sampling": pi}
    check_invariants(first, first.copy())
    for key in first:
        with pytest.raises(AssertionError, match=key):
            check_invariants({**first, key: first[key][::-1] + 0.2}, first)


def test_design_one_weights() -> None:
    from tests.diagnostics.x315_block_noise.fits import check_weights

    frame = pd.DataFrame(
        {"W1": [0.0, 1.0, 2.0], "W2": [0.0, 1.0, 0.0], "Y": [1, 0, 0], "w": [0.1, 0.45, 0.45]}
    )
    sample = population(1, frame, {})
    check_weights(sample, 3 * frame["w"].to_numpy(), None)
    with pytest.raises(AssertionError, match="normalized design weights"):
        check_weights(sample, np.ones(3), None)


def test_iid_variance_mutation() -> None:
    from tests.diagnostics.x315_block_noise.fits import check_design_variance

    case = np.array([True, True, False, False])
    curve = np.array([2.0, 4.0, -5.0, -1.0])
    mapped = np.sqrt(1.5) * np.array([-1.0, 1.0, -2.0, 2.0])
    check_design_variance(curve, mapped, case)
    with pytest.raises(AssertionError, match="design-I conditional variance"):
        check_design_variance(curve, curve, case)


def test_signed_atc_covariance_and_package_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from cleverly.inference import make_estimate, reference_quantile
    from tests.diagnostics.x315_block_noise.fits_readings import bounds

    # A nonzero covariance makes the two SEs different. The mocked one-sided
    # package limits use twice the SE the registration reads.
    curve = np.array([-1.0, 1.0, -1.0, 1.0])
    target = make_estimate("atc", 1.5, curve, n=4, rule_widened=False)
    bias = np.array([-1.0, 1.0, 0.0, 0.0])
    low, high = math.sqrt(2 / 12), math.sqrt(10 / 12)
    ends = {"lower": ovb.Bound(0.5, low, None), "upper": ovb.Bound(2.5, high, None)}
    critical = reference_quantile(0.1)
    package = SimpleNamespace(
        level=0.95,
        confounding_strength=0.5,
        ci_lower=0.5 - 2 * critical * low,
        ci_upper=2.5 + 2 * critical * high,
    )
    monkeypatch.setattr(ovb, "parameter_rows", lambda *args: SimpleNamespace(bounds=ends))
    monkeypatch.setattr(
        ovb.omitted_variable_module, "omitted_variable_bounds", lambda *args, **kwargs: package
    )
    monkeypatch.setattr(
        ovb.omitted_variable_module,
        "sensitivity_elements",
        lambda *args, **kwargs: SimpleNamespace(psi_max_bias=2 * bias),
    )
    base = {"multiplier": 2.0, "status": "influence_curve", "supported": True}
    truths = ovb.truths("binary_unbalanced")
    rows = bounds({"atc": target}, truths, "atc", base)
    for end, se in (("lower", low), ("upper", high)):
        assert rows["atc_" + end]["log_se"] == pytest.approx(math.log(se))
        assert rows["atc_" + end]["package_se"] == pytest.approx(2 * se)
    ends["lower"] = ovb.Bound(0.5, high, None)
    with pytest.raises(ValueError, match="full bound SE"):
        bounds({"atc": target}, truths, "atc", base)
