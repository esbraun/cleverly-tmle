r"""The continuous-dose working model's weighted fluctuation (X158-F6, on X158-F2's estimand).

The scoring covariate is :math:`H = h\varphi/g`: at the observed dose it carries the indicator
of the dose range, and at a quadrature node :math:`a_k` it is
:math:`h\varphi(a_k)/g(a_k \mid W)`.  The fluctuation is fitted along :math:`h\varphi` with the
observation weights times :math:`1/g(A \mid W)`, so it solves the same score
:math:`P_n[w H (Y - \bar Q^*)] = 0`, and the targeted node predictions are
:math:`\operatorname{expit}(\operatorname{logit}\bar Q + h\varphi(a_k)^\top\epsilon)`.  The
shift at the nodes is then bounded by :math:`|\epsilon|\max|h\varphi|`; with :math:`H` itself
as the covariate it grows like :math:`1/g(a_k \mid W)`.

The checks: the library fit equals an independent reimplementation of the weighted
fluctuation on the alarm law; the efficient score is solved, and fails when the :math:`1/g`
fitting weights are dropped; the node shift is bounded where the old covariate's is huge;
the linear fluctuation is the closed-form weighted least-squares solve; a row with
:math:`g = 0` and a zero numerator gives no NaN; ``target_weights=True`` gives the same fit;
and fold-wise targeting restricts and stitches the fitting form, so each fold moves its nodes
along :math:`h\varphi`.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin

from cleverly.estimators import TMLE
from cleverly.estimators.targeting import build_submodel
from cleverly.fluctuation.iterative import InitialFit, solve_fluctuation
from cleverly.fluctuation.node_arms import NodeArms
from cleverly.fluctuation.submodel import FittingForm, Submodel, restrict, stitch
from cleverly.learners.density import bin_edges, default_density_bins
from cleverly.msm import MSM
from cleverly.utils.bounds import OutcomeFloor

# These checks read the first-order curve.
pytestmark = pytest.mark.usefixtures("first_order_projections")

#: The library's default bound on targeted predictions.
ALPHA = 0.9995
#: The tail interval of the alarm law, where the old covariate saturated the logistic.
INTERVAL = (1.5, 4.0)


# ----------------------------------------------------------------------------- the alarm law


def q_alarm(a: Any, w1: Any, w2: Any) -> np.ndarray:
    return np.asarray(expit(-0.5 + 0.6 * np.sin(a) + 0.5 * w1 - 0.4 * w2))


def q_wrong(a: Any, w1: Any, w2: Any) -> np.ndarray:
    """The alarm law's outcome regression without the dose term and ``W2``."""
    return np.asarray(expit(-0.4 + 0.5 * w1 + 0.0 * a + 0.0 * w2))


def alarm_sample(n: int, seed: int) -> pd.DataFrame:
    """``A | W ~ N(2.5 + 0.6 W1 - 0.5 W2, 1)``, binary ``Y`` with a logistic regression."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = rng.binomial(1, 0.4, n).astype(float)
    a = 2.5 + 0.6 * w1 - 0.5 * w2 + rng.normal(size=n)
    y = rng.binomial(1, q_alarm(a, w1, w2)).astype(float)
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Y": y})


class KnownOutcome(ClassifierMixin, BaseEstimator):
    """A known outcome regression of ``[A, W1, W2]``: the law's, or a wrong one."""

    cleverly_learner_family = "known"

    def __init__(self, wrong: bool = False) -> None:
        self.wrong = wrong

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> KnownOutcome:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        p = (q_wrong if self.wrong else q_alarm)(design[:, 0], design[:, 1], design[:, 2])
        return np.column_stack([1.0 - p, p])


class TrueHazard(ClassifierMixin, BaseEstimator):
    """The law's bin hazards on the fit's own edges (design ``W1, W2, bin``)."""

    cleverly_learner_family = "known"

    def __init__(self, edges: Any = None) -> None:
        self.edges = edges

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> TrueHazard:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        edges = np.asarray(self.edges, dtype=float)
        k = design[:, 2].astype(int)
        mean = 2.5 + 0.6 * design[:, 0] - 0.5 * design[:, 1]
        lower = np.where(k == 0, -np.inf, edges[k])
        hazard = -np.expm1(norm.logsf(edges[k + 1] - mean) - norm.logsf(lower - mean))
        return np.column_stack([1.0 - hazard, hazard])


def alarm_fit(frame: pd.DataFrame, *, wrong: bool = False, **options: Any) -> Any:
    edges = bin_edges(frame["A"].to_numpy(), default_density_bins(len(frame)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(
                **{
                    "msm": MSM.linear(doses=INTERVAL),
                    "outcome_learner": KnownOutcome(wrong=wrong),
                    "treatment_learner": TrueHazard(edges=edges),
                    "cross_fit": False,
                    "random_state": 0,
                    "max_iter": 100,
                    "tol": 1e-12,
                    **options,
                }
            )
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                treatment_kind="continuous",
                covariates=["W1", "W2"],
            )
            .single()
        )


# ------------------------------------------------- an independent weighted fluctuation (msm-probe)


def shrink(p: np.ndarray) -> np.ndarray:
    return np.clip(p, 1.0 - ALPHA, ALPHA)


def newton(lq: np.ndarray, cov: np.ndarray, y: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Solve ``Pn[weight cov (Y - expit(lq + cov eps))] = 0`` by Newton with step halving."""

    def loglik(e: np.ndarray) -> float:
        eta = lq + cov @ e
        return float(np.mean(weight * (y * eta - np.logaddexp(0.0, eta))))

    eps = np.zeros(cov.shape[1])
    ll = loglik(eps)
    for _ in range(200):
        f = expit(lq + cov @ eps)
        score = (weight[:, None] * cov * (y - f)[:, None]).mean(0)
        if np.max(np.abs(score)) < 1e-14:
            break
        hessian = np.einsum("i,ip,iq->pq", weight * f * (1 - f), cov, cov) / y.size
        step = np.linalg.lstsq(hessian, score, rcond=None)[0]
        t = 1.0
        while t > 1e-12:
            candidate = eps + t * step
            value = loglik(candidate)
            if value >= ll - 1e-15 * abs(ll):
                break
            t *= 0.5
        eps, ll = candidate, value
    return eps


def weighted_reference(
    y: np.ndarray,
    a: np.ndarray,
    q_obs: np.ndarray,
    q_nodes: np.ndarray,
    g_obs: np.ndarray,
    nodes: np.ndarray,
    mass: np.ndarray,
    *,
    residual: str = "initial",
) -> tuple[np.ndarray, np.ndarray]:
    """``(beta, se)`` of the weighted fluctuation: covariate ``phi`` (``h = 1``), weights ``1/g``.

    The outer loop shrinks the targeted predictions to ``[1 - alpha, alpha]`` after each
    solve and re-solves until the score on the rows is zero, as the library's does.  The
    curve's residual is at the (bounded) initial ``Q`` (X158-F6); ``residual="targeted"``
    gives the ``Y - Q*`` curve the library used before, as a mutation.
    """
    n = y.size
    inside = ((a >= INTERVAL[0]) & (a <= INTERVAL[1])).astype(float)
    phi_obs = np.column_stack([inside, a * inside])
    phi_nodes = np.column_stack([np.ones_like(nodes), nodes])
    inverse_g = np.divide(1.0, g_obs, out=np.zeros(n), where=g_obs > 0)
    gram_inverse = np.linalg.inv(phi_nodes.T @ (mass[:, None] * phi_nodes))
    current_obs, current_nodes = shrink(q_obs), shrink(q_nodes)
    for _ in range(100):
        eps = newton(logit(current_obs), phi_obs, y, inverse_g)
        current_obs = shrink(expit(logit(current_obs) + phi_obs @ eps))
        current_nodes = shrink(expit(logit(current_nodes) + (phi_nodes @ eps)[None, :]))
        score = (inverse_g[:, None] * phi_obs * (y - current_obs)[:, None]).mean(0)
        if np.max(np.abs(score)) < 1e-12:
            break
    beta = gram_inverse @ (phi_nodes.T @ (mass * current_nodes.mean(0)))
    fitted = phi_nodes @ beta
    at = shrink(q_obs) if residual == "initial" else current_obs
    curve = (
        phi_obs * (inverse_g * (y - at))[:, None]
        + (current_nodes - fitted[None, :]) @ (mass[:, None] * phi_nodes)
    ) @ gram_inverse.T
    return beta, curve.std(0, ddof=1) / np.sqrt(n)


@pytest.mark.parametrize("seed", [500_000, 500_001, 500_002])
def test_the_fit_is_the_weighted_fluctuation_of_an_independent_reimplementation(
    seed: int,
) -> None:
    frame = alarm_sample(2000, seed)
    result = alarm_fit(frame)
    msm = result.nuisance.msm
    nodes = np.asarray(msm.dose_values[: msm.coarse])
    mass = np.asarray(msm.coarse_weights[0])
    a = frame["A"].to_numpy()
    w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
    beta, se = weighted_reference(
        frame["Y"].to_numpy(),
        a,
        q_alarm(a, w1, w2),
        q_alarm(nodes[None, :], w1[:, None], w2[:, None]),
        result.nuisance.density.density_at(a),
        nodes,
        mass,
    )
    reported = [result[f"msm[{term}]"] for term in ("(intercept)", "a")]
    np.testing.assert_allclose([r.psi for r in reported], beta, rtol=0, atol=1e-8)
    np.testing.assert_allclose([r.std_error for r in reported], se, rtol=0, atol=1e-8)


@pytest.mark.parametrize("cross_fit", [False, True])
def test_the_curve_reads_the_initial_residual_and_the_targeted_one_fails(cross_fit: bool) -> None:
    """With a wrong initial ``Q`` the fluctuation moves the rows by ``O(1)``, so the two
    residuals give materially different standard errors: the library's matches the
    initial-``Q`` curve and a mutation back to ``Y - Q*`` misses it (X158-F6).  The existing
    Gateaux test cannot see this, because the two curves agree at the truth."""
    frame = alarm_sample(2000, 500_006)
    result = alarm_fit(frame, wrong=True, cross_fit=cross_fit)
    msm = result.nuisance.msm
    nodes = np.asarray(msm.dose_values[: msm.coarse])
    mass = np.asarray(msm.coarse_weights[0])
    a = frame["A"].to_numpy()
    w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
    arguments = (
        frame["Y"].to_numpy(),
        a,
        q_wrong(a, w1, w2),
        q_wrong(nodes[None, :], w1[:, None], w2[:, None]),
        result.nuisance.density.density_at(a),
        nodes,
        mass,
    )
    beta, initial = weighted_reference(*arguments)
    _, targeted = weighted_reference(*arguments, residual="targeted")
    reported = [result[f"msm[{term}]"] for term in ("(intercept)", "a")]
    np.testing.assert_allclose([r.psi for r in reported], beta, rtol=0, atol=1e-8)
    np.testing.assert_allclose([r.std_error for r in reported], initial, rtol=0, atol=1e-8)
    assert np.max(np.abs(targeted / initial - 1.0)) > 0.02


@pytest.mark.parametrize("cross_fit", [False, True])
def test_the_score_row_reads_the_solved_equation_not_the_initial_residual_mean(
    cross_fit: bool,
) -> None:
    """The initial-residual curve's mean is not zero by design, so the score row subtracts the
    part it carries by construction and reads the targeted equation, which the fluctuation
    solved.  Witness: under a wrong ``Q`` the raw mean is far past the row's threshold, and a
    mutation that drops the offset fails the row (X158-F6)."""
    from dataclasses import replace

    from cleverly.validation.score import score_check

    frame = alarm_sample(2000, 500_006)
    result = alarm_fit(frame, wrong=True, cross_fit=cross_fit)
    rows = {row.name: row for row in score_check(result).rows}
    for term in ("(intercept)", "a"):
        name = f"msm[{term}]"
        estimate = result[name]
        row = rows[name]
        assert row.kind == "influence curve"
        assert row.passed, (name, row.score, row.threshold)
        raw = abs(float(np.mean(estimate.influence_curve)))
        assert raw > 10.0 * row.threshold, (name, raw, row.threshold)
        assert abs(replace(estimate, score_offset=0.0).score) > row.threshold


def test_the_linear_fluctuation_curve_reads_the_initial_residual() -> None:
    """The linear fluctuation's curve also reads ``Y - Q``: the reference solves the closed-form
    least squares with the ``1/g`` weights, moves the nodes by ``h phi(a_k)^T eps``, and its
    initial-residual curve gives the library's standard errors, while the targeted residual's
    differs by more than 2%."""
    frame = alarm_sample(2000, 500_006)
    result = alarm_fit(frame, wrong=True, fluctuation="linear")
    msm = result.nuisance.msm
    nodes = np.asarray(msm.dose_values[: msm.coarse])
    mass = np.asarray(msm.coarse_weights[0])
    a, y = frame["A"].to_numpy(), frame["Y"].to_numpy()
    w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
    g = result.nuisance.density.density_at(a)
    q_obs = q_wrong(a, w1, w2)
    q_nodes = q_wrong(nodes[None, :], w1[:, None], w2[:, None])
    inside = ((a >= INTERVAL[0]) & (a <= INTERVAL[1])).astype(float)
    phi_obs = np.column_stack([inside, a * inside])
    phi_nodes = np.column_stack([np.ones_like(nodes), nodes])
    inverse_g = np.divide(1.0, g, out=np.zeros(a.size), where=g > 0)
    eps = np.linalg.solve(
        phi_obs.T @ (inverse_g[:, None] * phi_obs), phi_obs.T @ (inverse_g * (y - q_obs))
    )
    targeted_nodes = q_nodes + (phi_nodes @ eps)[None, :]
    gram = np.linalg.inv(phi_nodes.T @ (mass[:, None] * phi_nodes))
    beta = gram @ (phi_nodes.T @ (mass * targeted_nodes.mean(axis=0)))
    plugin = (targeted_nodes - (phi_nodes @ beta)[None, :]) @ (mass[:, None] * phi_nodes)

    def standard_error(fitted: np.ndarray) -> np.ndarray:
        curve = (phi_obs * (inverse_g * (y - fitted))[:, None] + plugin) @ gram.T
        return np.asarray(curve.std(axis=0, ddof=1) / np.sqrt(a.size))

    initial = standard_error(q_obs)
    targeted = standard_error(q_obs + phi_obs @ eps)
    reported = [result[f"msm[{term}]"] for term in ("(intercept)", "a")]
    np.testing.assert_allclose([r.psi for r in reported], beta, rtol=0, atol=1e-8)
    np.testing.assert_allclose([r.std_error for r in reported], initial, rtol=0, atol=1e-8)
    assert np.max(np.abs(targeted / initial - 1.0)) > 0.02


# ------------------------------------------------------------------------- the efficient score


def _scoring_and_initial(result: Any, frame: pd.DataFrame) -> tuple[Submodel, InitialFit]:
    """The fit's submodel, rebuilt, and the wrong initial regression at the rows and nodes."""
    submodel = build_submodel(
        result.data, result.nuisance, "msm", bounds=(0.0, 1.0), nuisance_bound=0.0
    )
    a = frame["A"].to_numpy()
    w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
    doses = result.nuisance.msm.dose_values
    # The fit's own layout (X142 9z Part B): node predictions read a row tile at a time.
    initial = InitialFit(
        q_wrong(a, w1, w2),
        NodeArms.from_matrix(
            tuple(submodel.arms),
            np.column_stack([q_wrong(dose, w1, w2) for dose in doses]),
        ),  # type: ignore[arg-type]
    )
    return submodel, initial


def _node(arms: Any, code: float, rows: np.ndarray | None = None) -> np.ndarray:
    """One node's values of a lazy mapping, for a check (no library reader does this)."""
    return np.asarray(arms.tile(rows)[:, arms.codes.index(float(code))])


def test_the_efficient_score_is_solved_and_dropping_the_density_weights_fails() -> None:
    frame = alarm_sample(2000, 500_003)
    result = alarm_fit(frame, wrong=True)
    y = frame["Y"].to_numpy()
    a = frame["A"].to_numpy()
    msm = result.nuisance.msm
    numerator = msm.observed_clever_design()
    covariate = numerator / result.nuisance.density.density_at(a)[:, None]

    def efficient_score(targeted: np.ndarray) -> np.ndarray:
        return np.asarray(np.mean(covariate * (y - targeted)[:, None], axis=0))

    submodel, initial = _scoring_and_initial(result, frame)
    np.testing.assert_allclose(submodel.observed, covariate, rtol=1e-12, atol=0)
    start = efficient_score(initial.started(OutcomeFloor.fixed(ALPHA)).observed)
    assert np.max(np.abs(start)) > 0.02
    solved = solve_fluctuation(
        y,
        initial,
        submodel,
        np.ones(y.size),
        max_iter=100,
        tol=1e-12,
        floor=OutcomeFloor.fixed(0.9995),
    )
    assert np.max(np.abs(efficient_score(solved.targeted.observed))) < 1e-10
    np.testing.assert_allclose(result.fluctuations["msm"].epsilon, solved.epsilon, atol=1e-10)

    assert submodel.fitting is not None
    mutated = replace(submodel, fitting=FittingForm(submodel.fitting.submodel, np.ones(y.size)))
    unweighted = solve_fluctuation(
        y,
        initial,
        mutated,
        np.ones(y.size),
        max_iter=100,
        warn=False,
        floor=OutcomeFloor.fixed(0.9995),
    )
    assert np.max(np.abs(efficient_score(unweighted.targeted.observed))) > 1e-3


# --------------------------------------------------------------- a heavy-tailed toy, by hand


def toy(n: int = 400, seed: int = 7) -> dict[str, Any]:
    """``A | W ~ N(W, 0.4^2)`` against nodes on ``[-2, 2]``: ``g`` at far nodes is tiny."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a = w + 0.4 * rng.normal(size=n)
    y = rng.binomial(1, expit(0.8 * a)).astype(float)
    nodes = np.linspace(-2.0, 2.0, 9)
    inside = ((a >= -2.0) & (a <= 2.0)).astype(float)
    h_obs = 1.0 + 0.2 * np.abs(a)
    numerator_obs = (h_obs * inside)[:, None] * np.column_stack([np.ones(n), a])
    numerator_nodes = (1.0 + 0.2 * np.abs(nodes))[:, None] * np.column_stack(
        [np.ones_like(nodes), nodes]
    )
    g_obs = norm.pdf(a, loc=w, scale=0.4)
    g_nodes = norm.pdf(nodes[None, :], loc=w[:, None], scale=0.4)
    names = ("h_msm0", "h_msm1")
    fitting = Submodel(
        numerator_obs,
        {float(k): np.broadcast_to(numerator_nodes[k], (n, 2)).copy() for k in range(nodes.size)},
        names,
        "msm",
    )
    submodel = Submodel(
        numerator_obs / g_obs[:, None],
        {float(k): numerator_nodes[k][None, :] / g_nodes[:, k, None] for k in range(nodes.size)},
        names,
        "msm",
        fitting=FittingForm(fitting, 1.0 / g_obs),
    )
    initial = InitialFit(np.full(n, 0.5), {float(k): np.full(n, 0.5) for k in range(nodes.size)})
    return {"y": y, "submodel": submodel, "initial": initial, "g_obs": g_obs}


def test_the_node_shift_is_bounded_where_the_old_covariates_is_huge() -> None:
    case = toy()
    y, submodel, initial = case["y"], case["submodel"], case["initial"]
    weights = np.ones(y.size)
    new = solve_fluctuation(
        y, initial, submodel, weights, max_iter=100, tol=1e-12, floor=OutcomeFloor.fixed(0.9995)
    )
    assert submodel.fitting is not None
    fitting = submodel.fitting.submodel
    bound = np.linalg.norm(new.epsilon) * max(
        float(np.max(np.linalg.norm(values, axis=1))) for values in fitting.arms.values()
    )
    shift = max(
        float(np.max(np.abs(logit(new.targeted.arms[k]) - logit(initial.arms[k]))))
        for k in fitting.arms
    )
    assert shift <= bound * (1.0 + 1e-9)
    for k in fitting.arms:
        np.testing.assert_allclose(
            logit(new.targeted.arms[k]), fitting.arms[k] @ new.epsilon, atol=1e-9
        )
    assert bound < 5.0

    # The old submodel: the covariate h phi / g at the rows and the nodes, unit weights.
    old_submodel = replace(submodel, fitting=None)
    old = solve_fluctuation(
        y,
        initial,
        old_submodel,
        weights,
        max_iter=100,
        warn=False,
        floor=OutcomeFloor.fixed(0.9995),
    )
    old_shift = max(
        float(np.max(np.abs(old_submodel.arms[k] @ old.epsilon))) for k in old_submodel.arms
    )
    assert old_shift > 100.0 * bound


def test_the_linear_fluctuation_is_the_weighted_least_squares_solve() -> None:
    case = toy()
    y, submodel, initial, g_obs = case["y"], case["submodel"], case["initial"], case["g_obs"]
    rng = np.random.default_rng(3)
    weights = rng.uniform(0.5, 1.5, y.size)
    with warnings.catch_warnings():
        # The toy's linear fit leaves the unit interval at some nodes, which it warns about.
        warnings.simplefilter("ignore", UserWarning)
        solved = solve_fluctuation(
            y, initial, submodel, weights, kind="linear", floor=OutcomeFloor.fixed(0.9995)
        )
    assert submodel.fitting is not None
    x = submodel.fitting.submodel.observed
    fit_weights = weights / g_obs
    gram = x.T @ (fit_weights[:, None] * x)
    closed = np.linalg.solve(gram, x.T @ (fit_weights * (y - initial.observed)))
    np.testing.assert_allclose(solved.epsilon, closed, rtol=1e-10, atol=0)
    score = np.mean(
        weights[:, None] * submodel.observed * (y - solved.targeted.observed)[:, None], 0
    )
    np.testing.assert_allclose(score, 0.0, atol=1e-12)
    for k, values in submodel.fitting.submodel.arms.items():
        np.testing.assert_allclose(solved.targeted.arms[k], 0.5 + values @ closed, atol=1e-12)


# --------------------------------------------------------------------- a zero density, no NaN


class _Density:
    """Zero density at and below ``-1``, so the row at ``-1.5`` has ``g = 0``."""

    def density_at(self, treatment: Any) -> np.ndarray:
        a = np.asarray(treatment, dtype=float)
        return np.where(a <= -1.0, 0.0, 0.25)

    def _density_on(self, rows: np.ndarray, values: Any) -> np.ndarray:
        return np.broadcast_to(self.density_at(np.asarray(values)), (len(rows), len(values)))


class _Model:
    """A continuous working model on ``[-0.5, 0.5]`` with two nodes and ``phi = (1, a)``."""

    continuous = True
    dose_values = (-0.5, 0.5)
    arms = (0.0, 1.0)
    n_terms = 2

    def __init__(self, a: np.ndarray) -> None:
        self.a = a

    def observed_clever_design(self) -> np.ndarray:
        inside = ((self.a >= -0.5) & (self.a <= 0.5)).astype(float)
        return inside[:, None] * np.column_stack([np.ones_like(self.a), self.a])

    def grid_clever_design(self, rows: Any) -> np.ndarray:
        count = len(np.arange(self.a.size)[rows])
        return np.broadcast_to(np.array([[1.0, -0.5], [1.0, 0.5]]), (count, 2, 2)).copy()


def test_a_zero_density_on_a_row_with_a_zero_numerator_gives_no_nan() -> None:
    a = np.array([-1.5, -0.4, -0.1, 0.0, 0.2, 0.3, 0.45, 0.8])
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    data = SimpleNamespace(treatment=a, n=a.size, has_missing_outcome=False, has_intermediate=False)
    nuisance = SimpleNamespace(msm=_Model(a), density=_Density())
    with np.errstate(divide="raise", invalid="raise"):
        submodel = build_submodel(
            data,  # type: ignore[arg-type]
            nuisance,  # type: ignore[arg-type]
            "msm",
            bounds=(0.0, 1.0),
            nuisance_bound=0.0,
        )
    assert submodel.fitting is not None
    assert submodel.fitting.scale[0] == 0.0
    assert np.all(np.isfinite(submodel.fitting.scale))
    initial = InitialFit(
        np.full(a.size, 0.4),
        NodeArms.from_matrix(
            (0.0, 1.0), np.column_stack([np.full(a.size, 0.4), np.full(a.size, 0.6)])
        ),  # type: ignore[arg-type]
    )
    for kind in ("logistic", "linear"):
        solved = solve_fluctuation(
            y, initial, submodel, np.ones(a.size), kind=kind, floor=OutcomeFloor.fixed(0.9995)
        )
        assert np.all(np.isfinite(solved.epsilon))
        assert np.all(np.isfinite(solved.targeted.arms.tile()))  # type: ignore[attr-defined]
        assert np.all(np.isfinite(solved.targeted.observed))


def test_target_weights_asks_for_the_same_weighted_fit() -> None:
    frame = alarm_sample(1000, 500_004)
    plain = alarm_fit(frame, wrong=True)
    weighted = alarm_fit(frame, wrong=True, target_weights=True)
    for term in ("(intercept)", "a"):
        assert weighted[f"msm[{term}]"].psi == plain[f"msm[{term}]"].psi
        assert weighted[f"msm[{term}]"].std_error == plain[f"msm[{term}]"].std_error


def test_restrict_and_stitch_carry_the_fitting_form() -> None:
    submodel = toy()["submodel"]
    assert submodel.fitting is not None
    folds = np.array_split(np.random.default_rng(5).permutation(submodel.n), 3)
    back = stitch([(rows, restrict(submodel, rows)) for rows in folds], submodel.n)
    assert back.fitting is not None
    np.testing.assert_array_equal(back.fitting.scale, submodel.fitting.scale)
    np.testing.assert_array_equal(
        back.fitting.submodel.observed, submodel.fitting.submodel.observed
    )
    for level, values in submodel.fitting.submodel.arms.items():
        np.testing.assert_array_equal(back.fitting.submodel.arms[level], values)
    with pytest.raises(ValueError, match="fitting form"):
        submodel.map_arms(np.sign)


def test_each_fold_moves_its_nodes_along_the_fitting_covariate() -> None:
    frame = alarm_sample(1000, 500_005)
    result = alarm_fit(frame, wrong=True, cross_fit=True, targeting_scheme="fold")
    fluctuation = result.fluctuations["msm"]
    np.testing.assert_allclose(fluctuation.score, 0.0, atol=1e-9)
    msm = result.nuisance.msm
    w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
    assert len(fluctuation.folds) > 1
    for fold in fluctuation.folds:
        rows = np.asarray(fold.index)
        for code, dose in zip(msm.arms, msm.dose_values, strict=True):
            moved = logit(_node(fluctuation.targeted.arms, code, rows))
            initial = logit(q_wrong(dose, w1[rows], w2[rows]))
            np.testing.assert_allclose(
                moved - initial, np.array([1.0, dose]) @ fold.epsilon, atol=1e-9
            )


@pytest.mark.parametrize(
    "options",
    [{"targeting": "one_step"}, {"stopping": "sample_size"}, {"step_bound": 0.05, "max_iter": 500}],
)
def test_the_one_step_walk_and_the_ruled_and_bounded_solvers_move_along_the_fitting_form(
    options: dict[str, Any],
) -> None:
    """Every node moves by ``h phi(a_k)' c`` for one vector ``c`` shared by all rows.

    Along the scoring covariate ``H = h phi / g`` the move would differ row by row with
    ``1/g(a_k | W)``, so a walk or solver that ignored the fitting form fails: the one-step
    walk, the ruled solver (``stopping="sample_size"``) and the bounded one (``step_bound``).
    """
    frame = alarm_sample(1000, 500_007)
    result = alarm_fit(frame, wrong=True, **options)
    msm = result.nuisance.msm
    w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
    targeted = result.fluctuations["msm"].targeted
    moves, design = [], []
    for code, dose in zip(msm.arms, msm.dose_values, strict=True):
        moves.append(logit(_node(targeted.arms, code)) - logit(q_wrong(dose, w1, w2)))
        design.append(np.tile([1.0, dose], (len(frame), 1)))
    move, basis = np.concatenate(moves), np.vstack(design)
    shared, *_ = np.linalg.lstsq(basis, move, rcond=None)
    assert np.abs(shared).max() > 1e-4  # premise: the fit moved the nodes
    np.testing.assert_allclose(move, basis @ shared, atol=1e-9)
