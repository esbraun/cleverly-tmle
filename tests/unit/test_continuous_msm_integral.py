r"""The continuous-dose working model targets the integral over its dose range, exactly.

The estimand is the projection of the dose-response surface on Lebesgue measure over
``[doses[0], doses[-1]]`` (X158-F2):

.. math::

    \int_{d_1}^{d_K} E_W\big[h(a, V)\,\varphi(a, V)\,(\bar Q_0(a, W) - m(a, V; \beta))\big]\,da
    = 0.

The law is finite in ``W`` and its dose density is constant on each bin, so the weighted law
rows below *are* the law (``P_n = P_0``), and the fit gets the true density through a stub
of the density fit and a known **wrong** outcome regression.  With the true density the
remainder is zero, so once the score is solved the targeted plug-in is the truth.  Under the
identity link with the linear fluctuation every integrand is a polynomial of degree at most
four on each piece of the rule, so the composite Gauss-Legendre rule is exact and so is the
estimate.  Under the logistic fluctuation and the log and logit links the targeted
predictions are not polynomial, and the tolerance is measured against a 64-node rule.

Each deliberate mutation (the trapezoid on the doses, a rule without the density breaks, the
quadrature mass in the clever covariate, the observed-dose indicator dropped) must miss by
more than a hundred times the tolerance.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

import cleverly.estimators._nuisance as nuisance_module
from cleverly.dose_response import density_breaks
from cleverly.estimators import TMLE
from cleverly.exceptions import DataWarning
from cleverly.learners.density import ConditionalDensity
from cleverly.msm import MSM, MSMRule, MSMSet, quadrature_shift, solve_projection
from tests.unit._declaration_support import tmle_module

#: The dose density is constant on each of these bins, and differs by ``W``.
EDGES = np.array([-1.0, 0.5, 1.5, 2.5, 3.5, 4.5, 6.0])
MASS = np.array(
    [
        [0.10, 0.15, 0.25, 0.25, 0.15, 0.10],
        [0.20, 0.20, 0.20, 0.15, 0.15, 0.10],
        [0.05, 0.10, 0.20, 0.25, 0.20, 0.20],
    ]
)
P_W = np.array([0.3, 0.45, 0.25])
#: The dose range lies inside the support, so rows outside it carry the indicator's zero.
DOSES = (0.2, 1.0, 2.9, 4.1)
LOWER, UPPER = DOSES[0], DOSES[-1]


def g_true(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    widths = np.diff(EDGES)
    index = np.clip(np.searchsorted(EDGES, a, side="right") - 1, 0, widths.size - 1)
    return MASS[w.astype(int), index] / widths[index]


def q_true(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    return 0.2 + 0.08 * a - 0.006 * a * a + 0.05 * w


def q_wrong(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Wrong, and with a jump at a density edge inside the range."""
    return q_true(a, w) + 0.04 - 0.02 * a + 0.01 * w * a + 0.03 * (a >= 2.5)


@dataclass(frozen=True)
class Weight:
    """A non-constant known ``h(a, V)``, linear in the dose."""

    def __call__(self, dose: Any, frame: Any) -> np.ndarray:
        return 1.0 + 0.3 * np.asarray(dose, dtype=float) + 0.2 * np.asarray(frame["W"])


def law_rows() -> pd.DataFrame:
    """The law as weighted rows, broken at every edge and dose: ``P_n`` is ``P_0``."""
    points = np.unique(np.concatenate([EDGES, DOSES]))
    x, wq = np.polynomial.legendre.leggauss(8)
    records = []
    for w in range(3):
        for left, right in itertools.pairwise(points):
            a = 0.5 * (right - left) * x + 0.5 * (right + left)
            mass = 0.5 * (right - left) * wq * P_W[w] * g_true(a, np.full(a.size, w))
            q = q_true(a, np.full(a.size, w))
            for y, p in ((1.0, q), (0.0, 1.0 - q)):
                records.append(pd.DataFrame({"A": a, "W": float(w), "Y": y, "p": mass * p}))
    return pd.concat(records, ignore_index=True)


def truth(link: str, nodes_per_piece: int = 64) -> np.ndarray:
    """The integral projection of ``Q_0`` under ``P_W``, on a fine independent rule."""
    points = np.unique(np.concatenate([[LOWER, UPPER], EDGES[(EDGES > LOWER) & (EDGES < UPPER)]]))
    x, wq = np.polynomial.legendre.leggauss(nodes_per_piece)
    a = np.concatenate([0.5 * (r - l) * x + 0.5 * (r + l) for l, r in itertools.pairwise(points)])
    da = np.concatenate([0.5 * (r - l) * wq for l, r in itertools.pairwise(points)])
    w = np.arange(3.0)
    design = np.stack(
        [np.ones((3, a.size)), np.broadcast_to(a, (3, a.size)), np.repeat(w[:, None], a.size, 1)],
        axis=2,
    )
    h = 1.0 + 0.3 * a[None, :] + 0.2 * w[:, None]
    q = q_true(a[None, :], w[:, None])
    return solve_projection(design, h * da[None, :], q, P_W / P_W.mean(), link).beta


class WrongOutcome(ClassifierMixin, BaseEstimator):
    """A known wrong outcome regression of ``[A, W]``; ``wiggle`` adds an oscillation."""

    cleverly_learner_family = "known"

    def __init__(self, wiggle: float = 0.0) -> None:
        self.wiggle = wiggle

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> WrongOutcome:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        p = q_wrong(design[:, 0], design[:, 1]) + self.wiggle * np.sin(9.0 * design[:, 0])
        return np.column_stack([1.0 - p, p])


@dataclass(frozen=True)
class TrueDensity(ConditionalDensity):
    """The fitted density's interface with the law's own piecewise-constant density."""

    w: np.ndarray | None = None

    def density_at(self, treatment: Any) -> np.ndarray:  # type: ignore[override]
        assert self.w is not None
        return g_true(np.asarray(treatment, dtype=float), self.w)


def true_density(learner: Any, covariates: Any, treatment: Any, *args: Any, **kwargs: Any) -> Any:
    w = np.asarray(covariates, dtype=float)[:, 0]
    probabilities = MASS[w.astype(int)]
    density = TrueDensity(probabilities, EDGES, np.ones(EDGES.size - 1, dtype=bool), w=w)
    return density, {}


def rule(nodes_per_piece: int = 4, *, breaks: bool = True) -> MSMRule:
    points = (*DOSES, *density_breaks(EDGES)) if breaks else DOSES
    return MSMRule.build(LOWER, UPPER, points, nodes_per_piece)


def trapezoid() -> MSMRule:
    """Today's rule before the fix: trapezoid weights on the declared doses."""
    a = np.asarray(DOSES)
    mass = np.r_[np.diff(a)[0] / 2, (a[2:] - a[:-2]) / 2, np.diff(a)[-1] / 2]
    return MSMRule(a, mass, a, mass, tuple(DOSES))


def fit(
    monkeypatch: pytest.MonkeyPatch,
    link: str = "identity",
    fluctuation: str = "linear",
    the_rule: MSMRule | None = None,
    mutate: Any = None,
    outcome: Any = None,
    **options: Any,
) -> Any:
    chosen = rule() if the_rule is None else the_rule
    outcome = WrongOutcome() if outcome is None else outcome
    monkeypatch.setattr(nuisance_module, "fit_conditional_density", true_density)

    def evaluated(self: TMLE, data: Any) -> MSMSet:
        state = MSMSet.evaluate(self.msm, data, rule=chosen)
        return state if mutate is None else mutate(state)

    monkeypatch.setattr(TMLE, "_msm", evaluated)
    model = MSM.linear(
        modifiers=("W",),
        interaction=False,
        weights=Weight(),
        weights_kind="known",
        link=link,  # type: ignore[arg-type]
        doses=DOSES,
    )
    return (
        TMLE(
            **{
                "msm": model,
                "outcome_learner": outcome,
                "treatment_learner": WrongOutcome(),
                "cross_fit": False,
                "simultaneous": False,
                "fluctuation": fluctuation,
                "max_iter": 200,
                "tol": 1e-13,
                "random_state": 0,
                **options,
            }
        )
        .fit(
            law_rows(),
            outcome="Y",
            treatment="A",
            covariates=["W"],
            weights="p",
            treatment_kind="continuous",
        )
        .single()
    )


TERMS = ("(intercept)", "a", "W")


def estimate(result: Any) -> np.ndarray:
    return np.array([result[f"msm[{term}]"].psi for term in TERMS])


def untargeted(link: str, the_rule: MSMRule) -> np.ndarray:
    """The plug-in of the wrong regression on the fit's own rule."""
    w = np.arange(3.0)
    a = the_rule.nodes
    design = np.stack(
        [np.ones((3, a.size)), np.broadcast_to(a, (3, a.size)), np.repeat(w[:, None], a.size, 1)],
        axis=2,
    )
    h = 1.0 + 0.3 * a[None, :] + 0.2 * w[:, None]
    q = q_wrong(a[None, :], w[:, None])
    return solve_projection(design, h * the_rule.mass[None, :], q, P_W / P_W.mean(), link).beta


#: (link, fluctuation): the exact case first, then the cases with a measured tolerance.
CASES = [
    ("identity", "linear"),
    ("identity", "logistic"),
    ("log", "logistic"),
    ("logit", "logistic"),
]


def reference_rule() -> MSMRule:
    """The fit's rule, with a 64-node rule riding along as its "doubled" arms."""
    coarse, fine = rule(), rule(64)
    return MSMRule(coarse.nodes, coarse.mass, fine.nodes, fine.mass, coarse.breaks)


def gap(result: Any) -> float:
    """The fit's rule against the 64-node rule, on the same targeted predictions."""
    msm = result.nuisances[0].msm
    targeted = result.fluctuations["msm"].targeted
    predictions = np.column_stack([targeted.arms[arm] for arm in msm.arms])
    weights = result.data.weights
    coarse, fine = quadrature_shift(msm, predictions, weights, [np.arange(result.data.n)])
    return float(np.max(np.abs(coarse - fine)))


def test_the_law_rows_are_the_law() -> None:
    rows = law_rows()
    assert rows["p"].sum() == pytest.approx(1.0, abs=1e-12)
    for w in range(3):
        assert rows.loc[rows["W"] == w, "p"].sum() == pytest.approx(P_W[w], abs=1e-12)


def test_the_truth_is_rule_independent() -> None:
    """The truth's own rule converged: 32 and 64 nodes per piece agree."""
    for link in ("identity", "log", "logit"):
        np.testing.assert_allclose(truth(link, 32), truth(link, 64), rtol=0, atol=1e-13)


def test_identity_linear_recovers_the_integral_truth_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = fit(monkeypatch)
    expected = truth("identity")
    np.testing.assert_allclose(estimate(result), expected, rtol=0, atol=1e-10)
    assert np.max(np.abs(untargeted("identity", rule()) - expected)) > 100 * 1e-10
    assert result.fluctuations["msm"].relative_score_norm < 1e-9


@pytest.mark.parametrize(("link", "fluctuation"), CASES[1:])
def test_every_link_recovers_the_integral_truth_to_the_rule_gap(
    monkeypatch: pytest.MonkeyPatch, link: str, fluctuation: str
) -> None:
    """``Q*`` is not polynomial here, so the tolerance is the measured rule gap."""
    result = fit(monkeypatch, link, fluctuation, reference_rule())
    tol = max(10 * gap(result), 1e-12)
    expected = truth(link)
    np.testing.assert_allclose(estimate(result), expected, rtol=0, atol=tol)
    assert np.max(np.abs(untargeted(link, rule()) - expected)) > 100 * tol


def unmasked(state: MSMSet) -> MSMSet:
    """Mutation: the observed-dose indicator ``1{A in [d_1, d_K]}`` dropped."""
    a = np.asarray(state.observed_design)[:, 1]
    w = np.asarray(state.observed_design)[:, 2]
    return replace(state, observed_weights=1.0 + 0.3 * a + 0.2 * w)


def mass_in_covariate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation: the quadrature mass multiplied into the clever covariate at the nodes."""

    def design(self: MSMSet) -> tuple[np.ndarray, np.ndarray]:
        assert self.observed_design is not None and self.observed_weights is not None
        grid = self.design * np.asarray(self.weights)[:, :, None]
        observed = np.asarray(self.observed_design) * np.asarray(self.observed_weights)[:, None]
        return observed, grid

    monkeypatch.setattr(MSMSet, "continuous_clever_design", design)


MUTATIONS = ("trapezoid", "no_density_breaks", "mass_in_covariate", "no_indicator")


@pytest.mark.parametrize("mutation", MUTATIONS)
@pytest.mark.parametrize(("link", "fluctuation"), [("identity", "linear"), ("logit", "logistic")])
def test_each_mutation_misses_the_truth(
    monkeypatch: pytest.MonkeyPatch, mutation: str, link: str, fluctuation: str
) -> None:
    """Each by more than 100 times the tolerance frozen from the unmutated fit."""
    with pytest.MonkeyPatch.context() as clean:
        reference = fit(clean, link, fluctuation, reference_rule())
        tol = 1e-10 if link == "identity" else max(10 * gap(reference), 1e-12)
    # The rules without the density's edges would trip the fit's own guard first.
    monkeypatch.setattr(tmle_module, "check_density_breaks", lambda *args: None)
    options: dict[str, Any] = {}
    if mutation == "trapezoid":
        options["the_rule"] = trapezoid()
    elif mutation == "no_density_breaks":
        options["the_rule"] = rule(breaks=False)
    elif mutation == "mass_in_covariate":
        mass_in_covariate(monkeypatch)
    else:
        options["mutate"] = unmasked
    mutated = fit(monkeypatch, link, fluctuation, **options)
    assert np.max(np.abs(estimate(mutated) - truth(link))) > 100 * tol


def test_a_rule_without_the_density_edges_is_refused_after_the_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(RuntimeError, match="does not break at the density edge"):
        fit(monkeypatch, the_rule=rule(breaks=False))


@pytest.mark.parametrize(
    ("link", "fluctuation", "options"),
    [
        ("identity", "linear", {}),
        ("log", "logistic", {}),
        ("logit", "logistic", {}),
        ("logit", "logistic", {"targeting": "one_step"}),
        ("identity", "linear", {"cross_fit": True, "targeting_scheme": "fold", "n_folds": 2}),
    ],
)
def test_the_doubled_rule_rides_along_without_moving_the_fit(
    monkeypatch: pytest.MonkeyPatch, link: str, fluctuation: str, options: dict[str, Any]
) -> None:
    """Removing the doubled rule's arms leaves estimate, curve and path bit-identical."""
    coarse = rule()
    alone = MSMRule(coarse.nodes, coarse.mass, np.empty(0), np.empty(0), coarse.breaks)
    with pytest.MonkeyPatch.context() as other:
        without = fit(other, link, fluctuation, alone, **options)
    with_fine = fit(monkeypatch, link, fluctuation, coarse, **options)
    assert with_fine.nuisances[0].msm.fine_weights.shape[1] == 2 * coarse.nodes.size
    for term in TERMS:
        a, b = with_fine[f"msm[{term}]"], without[f"msm[{term}]"]
        assert a.psi == b.psi
        np.testing.assert_array_equal(a.influence_curve, b.influence_curve)
    if "msm" in with_fine.fluctuations:
        np.testing.assert_array_equal(
            with_fine.fluctuations["msm"].epsilon, without.fluctuations["msm"].epsilon
        )


def test_a_rule_too_coarse_for_q_warns_and_withholds_the_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two nodes per piece on an oscillating ``Q``: the doubled rule moves the fit."""
    with pytest.warns(DataWarning, match="doubling the continuous MSM's quadrature"):
        result = fit(monkeypatch, the_rule=rule(2), outcome=WrongOutcome(wiggle=0.3))
    for term in TERMS:
        support = result[f"msm[{term}]"].support
        assert support.label == "experimental"
        assert "Doubling the continuous MSM's quadrature" in support.reason


def test_a_smooth_q_on_the_default_rule_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataWarning)
        result = fit(monkeypatch)
    for term in TERMS:
        assert "quadrature" not in result[f"msm[{term}]"].support.reason


# ------------------------------------------------------------------ memory and the dose curve


def _probe_frame(n: int) -> tuple[pd.DataFrame, Any]:
    from cleverly import PointTreatment

    rng = np.random.default_rng(0)
    w = rng.normal(size=(n, 3))
    a = 0.5 * w[:, 0] + rng.normal(size=n)
    y = a + w.sum(axis=1) + rng.normal(size=n)
    frame = pd.DataFrame({"W0": w[:, 0], "W1": w[:, 1], "W2": w[:, 2], "A": a, "Y": y})
    design = PointTreatment(
        outcome="Y", treatment="A", adjustment=["W0", "W1", "W2"], treatment_kind="continuous"
    )
    return frame, design


class _NeverFit(ClassifierMixin, BaseEstimator):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _NeverFit:
        raise AssertionError("a learner was fitted before the memory refusal")

    def predict(self, X: Any) -> np.ndarray:
        raise AssertionError("never fitted")

    def predict_proba(self, X: Any) -> np.ndarray:
        raise AssertionError("never fitted")


def test_the_memory_guard_refuses_before_any_learner(monkeypatch: pytest.MonkeyPatch) -> None:
    import cleverly.utils.memory as memory_module
    from cleverly import CausalStudy, MSMProjection
    from cleverly.exceptions import MethodConfigurationError

    monkeypatch.setattr(memory_module, "available_memory", lambda: 1024)
    frame, design = _probe_frame(300)
    study = CausalStudy(frame, design=design)
    projection = MSMProjection(MSM.linear(doses=(-1.0, 1.0)))
    options = {"outcome_learner": _NeverFit(), "treatment_learner": _NeverFit()}
    with pytest.raises(MethodConfigurationError, match="quadrature doses") as raised:
        study.estimate(projection, q_bounds=(-20.0, 20.0), random_state=0, **options)
    assert "nodes_per_piece" in str(raised.value)
    with pytest.raises(MethodConfigurationError, match="quadrature doses"):
        study.planned_fits(projection, q_bounds=(-20.0, 20.0), **options)


@pytest.mark.parametrize("n", [1_000, 2_000])
def test_the_measured_peak_lies_in_the_memory_models_band(n: int) -> None:
    """Measured 1.04 and 0.88 of the prediction at these sizes; 0.88 to 0.94 at scale."""
    import tracemalloc

    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly import CausalStudy, MSMProjection
    from cleverly.msm import continuous_msm_memory

    frame, design = _probe_frame(n)
    model = MSM.linear(doses=(-1.25, 1.25), modifiers=("W1",))
    tracemalloc.start()
    try:
        result = CausalStudy(frame, design=design).estimate(
            MSMProjection(model),
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            q_bounds=(-30.0, 30.0),
            random_state=0,
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    predicted = continuous_msm_memory(n, len(result.nuisance.msm.arms), 3, 1)
    assert 0.75 < peak / predicted < 1.15


def _old_quadrature(curve: Any, extra: Any, refine: int) -> tuple[np.ndarray, np.ndarray]:
    """``DoseResponse.quadrature`` as it was before the shared rule helper."""
    lower, upper = curve.support
    extra = np.asarray(list(extra), dtype=float)
    extra = extra[(extra > lower) & (extra < upper)]
    points = np.unique(np.concatenate([curve.breaks(), extra]))
    x, wq = np.polynomial.legendre.leggauss(int(curve.nodes_per_piece) * int(refine))
    nodes, masses = [], []
    for left, right in itertools.pairwise(points):
        nodes.append(0.5 * (right - left) * x + 0.5 * (right + left))
        masses.append(0.5 * (right - left) * wq)
    node, mass = np.concatenate(nodes), np.concatenate(masses)
    return node, np.vstack([mass * curve.weight(h, a0, node) for h, a0 in curve.pairs])


@pytest.mark.parametrize("refine", [1, 2])
def test_the_dose_curve_rule_is_unchanged_by_the_shared_helper(refine: int) -> None:
    from cleverly.dose_response import DoseResponse

    curve = DoseResponse(doses=(0.0, 0.4, 2.5, 4.6), bandwidths=(0.7, 1.3), support=(-0.5, 5.0))
    for extra in ((), density_breaks(EDGES), (-3.0, 0.4, 9.0)):
        rule_now = curve.quadrature(extra, refine=refine)
        nodes, weights = _old_quadrature(curve, extra, refine)
        np.testing.assert_array_equal(rule_now.nodes, nodes)
        np.testing.assert_array_equal(rule_now.weights, weights)
