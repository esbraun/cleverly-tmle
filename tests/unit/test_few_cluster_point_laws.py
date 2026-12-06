"""Test 10 (X54 (l) S-l1): the point laws' exact truths against Monte Carlo and each other.

Each truth is checked three ways: against an independent Monte Carlo of the counterfactual
means on rows drawn from the law (the latent and the size drawn, the logit's expit averaged, so
the only error is sampling); against itself at fewer quadrature nodes; and, for the share
laws, against the confirmation's registered truths. Node counts: 400 against 300 (300 against
400 for the dose laws' outer rule). A draw's observed mean and treated share
are checked against the truths of the natural course, which pins :func:`draw` to the law the
truths integrate.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from tests.studies import few_cluster_confirm as confirm
from tests.studies import few_cluster_point_laws as laws
from tests.studies.clustered_unequal_laws import SIZES

ROWS = 400_000
#: Monte Carlo SEs a truth may sit from its estimate.
SES = 5.0
BINARY = [name for name, law in laws.LAWS.items() if law.treatment in ("binary", "crd")]


def _rows(spec: laws.PointLaw, seed: int, level: str | None = None, stratum: float = 1.0):
    """``ROWS`` rows of the law (or of one stratum): covariates, latent and size."""
    rows = laws.population(spec, level, stratum)
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(ROWS, 4)) * np.array(rows.law.sd) + np.array(rows.law.mean)
    size = rng.choice(np.array(rows.sizes), size=ROWS, p=np.array(rows.weights))
    return g[:, :3], g[:, 3], size


def _close(truth: float, values: np.ndarray) -> None:
    estimate, se = float(values.mean()), float(values.std() / np.sqrt(values.size))
    assert abs(truth - estimate) <= SES * se + 1e-12, (truth, estimate, se)


def _h(spec, arm, covariates, u, size):
    return expit(laws.arm_logit(spec, arm, covariates, u, size))


@pytest.mark.parametrize("law", ["equal10_share", "unequal_share"])
def test_the_share_laws_reproduce_the_confirmation_truths(law):
    truth = laws.binary_truth(laws.LAWS[law])
    for key, value in confirm.law_truth(law).items():
        assert truth[key] == pytest.approx(value, abs=1e-12), key


@pytest.mark.parametrize("law", ["equal10", "unequal_informative", "equal10_arms", "unequal_arms"])
def test_part_k_laws_reproduce_their_registered_truths(law):
    from tests.studies import few_cluster_arm_means as arm_means

    truth = laws.binary_truth(laws.LAWS[law])
    for key in ("ey0", "ey1", "ate"):
        assert truth[key] == pytest.approx(arm_means.law_truth(law)[key], abs=1e-12), key
    assert laws.LAWS[law].covariates == ("W1", "W2")


@pytest.mark.parametrize("law", BINARY)
def test_the_binary_truths_match_a_monte_carlo(law):
    spec = laws.LAWS[law]
    covariates, u, size = _rows(spec, 1)
    h0, h1 = _h(spec, 0.0, covariates, u, size), _h(spec, 1.0, covariates, u, size)
    g = laws.propensities(spec, covariates)[:, 1]
    truth = laws.binary_truth(spec)
    _close(truth["ey0"], h0)
    _close(truth["ey1"], h1)
    _close(truth["ey_obs"], g * h1 + (1 - g) * h0)
    _close(truth["att"] * float(g.mean()), g * (h1 - h0))
    for key, value in laws.binary_truth(spec, nodes=300).items():
        assert truth[key] == pytest.approx(value, abs=1e-11), key


@pytest.mark.parametrize(
    "law",
    [
        "equal10_share",
        "unequal_share",
        "equal10_rule",
        "unequal_ruleanti",
        "equal10_ruleanti_step1",
        "equal10_ruleweak_step1",
        "unequal_ruleweak_step1",
    ],
)
def test_the_regime_ipsi_and_tilt_truths_match_a_monte_carlo(law):
    spec = laws.LAWS[law]
    covariates, u, size = _rows(spec, 2)
    h0, h1 = _h(spec, 0.0, covariates, u, size), _h(spec, 1.0, covariates, u, size)
    w1, index = covariates[:, 0], covariates @ spec.propensity
    regimes = laws.regime_truth(spec)
    treat = {
        **{f"w1 > {t:.4f}": (w1 > t).astype(float) for t in laws.RULE_THRESHOLDS},
        **{f"q {b:g}": expit(b + 0.5 * w1) for b in laws.STOCHASTIC_INTERCEPTS},
        "w1 < 0": (w1 < 0).astype(float),
        "index < 0": (index < 0).astype(float),
    }
    for label, f in treat.items():
        _close(regimes[label], f * h1 + (1 - f) * h0)
    g = expit(index)
    for delta, value in laws.ipsi_truth(spec).items():
        f = delta * g / (delta * g + 1 - g)
        _close(value, f * h1 + (1 - f) * h0)
    for delta, value in laws.tilt_truth(spec).items():
        f = delta * g if delta <= 1 else 1 - (1 - g) / delta
        _close(value, f * h1 + (1 - f) * h0)
    fewer = laws.regime_truth(spec, nodes=300)
    assert all(regimes[k] == pytest.approx(fewer[k], abs=1e-11) for k in regimes)


@pytest.mark.parametrize("law", ["equal10_share", "unequal_share"])
def test_the_working_model_and_projection_solve_their_equations(law):
    """The coefficients zero the population estimating equations, evaluated by Monte Carlo on
    the rows (each equation's mean within its SEs), and agree at half the nodes."""
    spec = laws.LAWS[law]
    covariates, u, size = _rows(spec, 3)
    h = {a: _h(spec, a, covariates, u, size) for a in (0.0, 1.0)}
    w1 = covariates[:, 0]
    inverse = {"identity": lambda e: e, "log": np.exp, "logit": expit}
    for link in ("identity", "log", "logit"):
        beta = laws.msm_truth(spec, link)
        assert beta == pytest.approx(laws.msm_truth(spec, link, nodes=300), abs=1e-11)
        for column in range(4):
            terms = 0.0
            for a in (0.0, 1.0):
                phi = np.column_stack([np.ones_like(w1), np.full_like(w1, a), w1, a * w1])
                terms = terms + phi[:, column] * (h[a] - inverse[link](phi @ beta))
            _close(0.0, terms)
    phi = np.column_stack([np.ones_like(w1), w1])
    beta = laws.projection_truth(spec, "difference")
    for column in range(2):
        _close(0.0, phi[:, column] * (h[1.0] - h[0.0] - phi @ beta))
    beta = laws.projection_truth(spec, "log_ratio")
    for column in range(2):
        _close(0.0, phi[:, column] * ((h[1.0] + h[0.0]) * expit(phi @ beta) - h[1.0]))


@pytest.mark.parametrize("law", ["equal10_strata", "unequal_strata"])
@pytest.mark.parametrize("level", ["row", "cluster"])
def test_the_stratum_truths_match_a_monte_carlo(law, level):
    spec = laws.LAWS[law]
    for stratum in (0.0, 1.0):
        covariates, u, size = _rows(spec, 4, level, stratum)
        h0, h1 = _h(spec, 0.0, covariates, u, size), _h(spec, 1.0, covariates, u, size)
        g = laws.propensities(spec, covariates)[:, 1]
        truth = laws.stratum_truth(spec, level, stratum)
        _close(truth["ate"], h1 - h0)
        _close(truth["ey_obs"], g * h1 + (1 - g) * h0)
    # The strata carry different effects: strongly through V (its 0.8 aV term), weakly
    # through W1 (no aW1 term, so only the logit's curvature moves it).
    effects = [laws.stratum_truth(spec, level, s)["ate"] for s in (0.0, 1.0)]
    assert abs(effects[1] - effects[0]) > (0.05 if level == "cluster" else 0.001)


@pytest.mark.parametrize("law", ["equal10_share3", "unequal_share3"])
def test_the_three_arm_truths_and_shares(law):
    spec = laws.LAWS[law]
    covariates, u, size = _rows(spec, 5)
    for arm, value in laws.three_arm_truth(spec).items():
        _close(value, _h(spec, arm, covariates, u, size))
    shares = laws.three_arm_shares(spec)
    assert np.all((shares >= 0.2) & (shares <= 0.5)), shares


@pytest.mark.parametrize("law", ["equal10_dose", "unequal_dose", *laws.DOSE_STEP_LAWS])
def test_the_shift_truths_match_a_monte_carlo(law):
    spec = laws.LAWS[law]
    covariates, u, size = _rows(spec, 6)
    dose = covariates @ np.array(laws.DOSE_MEAN) + np.random.default_rng(7).normal(size=ROWS)
    for delta in (0.0, 0.5, -0.5):
        _close(
            laws.shift_truth(spec, delta),
            expit(laws.dose_logit(spec, dose + delta, covariates, u, size)),
        )
    if law == "equal10_dose":  # the size enters the dose logit additively, so one law suffices
        assert laws.shift_truth(spec, 0.5) == pytest.approx(
            laws.shift_truth(spec, 0.5, nodes=400), abs=1e-9
        )


@pytest.mark.parametrize("law", sorted(laws.LAWS))
def test_a_draw_is_the_law_the_truths_integrate(law):
    """Pooled draws: the observed outcome mean, and the treated share or dose mean."""
    spec = laws.LAWS[law]
    frames = [laws.draw(law, 200, seed) for seed in range(10)]
    y = np.concatenate([f["Y"].to_numpy() for f in frames])
    a = np.concatenate([f["A"].to_numpy() for f in frames])
    assert set(np.unique(np.concatenate([f["size"] for f in frames]))) <= set(SIZES.tolist())
    if spec.treatment == "dose":
        _close(laws.shift_truth(spec, 0.0), y)
        _close(0.0, a)
        return
    if spec.treatment == "three":
        g = np.concatenate([f[["g0", "g1", "g2"]].to_numpy() for f in frames])
        for arm in spec.arms:
            _close(float(g[:, int(arm)].mean()), (a == arm).astype(float))
        return
    if spec.strata:
        frame = frames[0]
        assert frame.groupby("cluster")["S_row"].nunique().eq(2).all()
        assert frame.groupby("cluster")["S_cluster"].nunique().eq(1).all()
        assert frame.drop_duplicates("cluster")["S_cluster"].sum() == 100
        return
    _close(laws.binary_truth(spec)["ey_obs"], y)
    if spec.treatment == "crd":
        assert all(f.groupby("cluster")["A"].sum().eq(5).all() for f in frames)
