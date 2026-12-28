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
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

import cleverly.estimators._nuisance as nuisance_module
from cleverly.dose_response import density_breaks
from cleverly.estimators import TMLE
from cleverly.exceptions import DataWarning
from cleverly.learners.density import ConditionalDensity
from cleverly.msm import MSM, MSMRule, MSMSet, quadrature_shift, solve_projection
from tests.unit._declaration_support import tmle_module

# These checks read the first-order curve.
pytestmark = pytest.mark.usefixtures("first_order_projections")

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


def node_predictions(targeted: Any, msm: MSMSet) -> np.ndarray:
    """``(n, K)`` targeted predictions at ``msm.arms``, read from the lazy node arms."""
    arms = targeted.arms
    return arms.tile()[:, [arms.codes.index(float(arm)) for arm in msm.arms]]


def gap(result: Any) -> float:
    """The fit's rule against the 64-node rule, on the same targeted predictions."""
    msm = result.nuisances[0].msm
    targeted = result.fluctuations["msm"].targeted
    predictions = node_predictions(targeted, msm)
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

    def grid(self: MSMSet, rows: Any) -> np.ndarray:
        return self.design_tile(rows) * self.weights_tile(rows)[:, :, None]

    monkeypatch.setattr(MSMSet, "grid_clever_design", grid)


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
    record = result.extra["msm_quadrature"]
    assert record["shift"] > record["limit"] == 0.05
    assert set(record["doubled_rule"]) == {f"msm[{term}]" for term in TERMS}
    assert any("quadrature" in str(w) for w in result.fit_warnings)


def test_the_quadrature_condition_survives_every_rebuild_of_the_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retarget and the truncation curve classify the fit again from its saved conditions.

    The shift is a condition of the fit (``config.support_conditions``), so a rebuilt label
    keeps it.  The cluster jackknife and the replicate refit refuse a continuous-treatment fit
    (its density is not a GLM), so no other rebuild composes with a continuous MSM.
    """
    from cleverly.sensitivity.positivity import truncation_curve

    with pytest.warns(DataWarning, match="doubling the continuous MSM's quadrature"):
        result = fit(monkeypatch, the_rule=rule(2), outcome=WrongOutcome(wiggle=0.3))
    assert any("quadrature" in c.condition for c in result.config.support_conditions)
    retargeted = result.estimator.retarget(
        result.data,
        result.repeats[0].nuisance,
        estimands=result.config.estimands,
        conditions=result.config.support_conditions,
    )[0]
    for term in TERMS:
        support = retargeted[f"msm[{term}]"].support
        assert support.label == "experimental"
        assert "Doubling the continuous MSM's quadrature" in support.reason
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        curve = truncation_curve(result, [0.01, 0.05])
    assert set(curve["support"]) == {"experimental"}
    assert curve["support_reason"].str.contains("Doubling the continuous MSM's quadrature").all()


def test_a_smooth_q_on_the_default_rule_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataWarning)
        result = fit(monkeypatch)
    for term in TERMS:
        assert "quadrature" not in result[f"msm[{term}]"].support.reason
    assert result.extra["msm_quadrature"]["shift"] < 0.05
    assert not any("quadrature" in c.condition for c in result.config.support_conditions)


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


class _NeverFitRegressor(RegressorMixin, BaseEstimator):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _NeverFitRegressor:
        raise AssertionError("a learner was fitted before the memory refusal")

    def predict(self, X: Any) -> np.ndarray:
        raise AssertionError("never fitted")


def test_the_memory_guard_refuses_before_any_learner(monkeypatch: pytest.MonkeyPatch) -> None:
    import cleverly.utils.memory as memory_module
    from cleverly import CausalStudy, MSMProjection
    from cleverly.estimators._memory import PointMemoryError

    monkeypatch.setattr(memory_module, "available_memory", lambda: 1024)
    frame, design = _probe_frame(300)
    study = CausalStudy(frame, design=design)
    projection = MSMProjection(MSM.linear(doses=(-1.0, 1.0)))
    options = {"outcome_learner": _NeverFitRegressor(), "treatment_learner": _NeverFit()}
    with pytest.raises(PointMemoryError, match="continuous-dose MSM's quadrature") as raised:
        study.estimate(projection, q_bounds=(-20.0, 20.0), random_state=0, **options)
    assert "nodes_per_piece" in str(raised.value)
    # The preview states the prediction and never refuses (X136 B3).
    planned = study.planned_fits(projection, q_bounds=(-20.0, 20.0), **options)
    assert any("continuous-dose MSM's quadrature" in note for note in planned.notes)


def test_the_memory_guard_counts_every_draw_and_each_parallel_replicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each kept cross-fitting draw and each bootstrap replicate running at once adds a copy,
    summed into the point fit's nuisance phase."""
    from cleverly import CausalStudy, MSMProjection
    from cleverly.data import CausalData
    from cleverly.estimators import _memory
    from cleverly.msm import continuous_msm_memory, continuous_msm_term, msm_rule

    frame, design = _probe_frame(300)
    model = MSM.linear(doses=(-1.0, 1.0))
    data = CausalData.from_frame(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W0", "W1", "W2"],
        treatment_kind="continuous",
    )
    the_rule = msm_rule(model, data)
    one = continuous_msm_memory(
        data.n,
        the_rule.nodes.size + the_rule.fine_nodes.size,
        len(model.terms),
        1,
        design_by_row=False,
        weights_by_row=False,
    )
    assert continuous_msm_term(model, data, None) == one
    seen: list[Any] = []
    original = _memory.predict

    def recording(counts: Any) -> Any:
        seen.append(counts)
        return original(counts)

    monkeypatch.setattr(_memory, "predict", recording)
    study = CausalStudy(frame, design=design)
    options = {"outcome_learner": _NeverFitRegressor(), "treatment_learner": _NeverFit()}
    for settings in ({"repeats": 3}, {"n_bootstrap": 4, "n_jobs": 2}):
        study.planned_fits(MSMProjection(model), q_bounds=(-20.0, 20.0), **settings, **options)
        counts = seen[-1]
        assert (counts.msm, counts.msm_copies) == (one, 3)
        prediction = original(counts)
        without = original(replace(counts, msm=0, msm_copies=0))
        assert prediction.nuisance == pytest.approx(without.nuisance + 3 * one)


class _DoseWeight:
    """A known weight function of the dose: it is read per row, so the weights vary by row."""

    def __call__(self, dose: Any, frame: Any) -> np.ndarray:
        return 1.0 + 0.1 * np.asarray(dose, dtype=float) ** 2 + 0.0 * np.asarray(frame["W1"])


def _strata_frame(n: int, strata: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    w = rng.normal(size=(n, 3))
    v = rng.integers(0, strata, size=n)
    a = 0.5 * w[:, 0] + rng.normal(size=n)
    y = a + w.sum(axis=1) + 0.3 * v + rng.normal(size=n)
    return pd.DataFrame({"W0": w[:, 0], "W1": w[:, 1], "W2": w[:, 2], "V": v, "A": a, "Y": y})


def _traced_peak(n: int, strata: int, model: MSM, options: dict[str, Any]) -> tuple[int, Any]:
    """The traced peak of a second fit (one-time allocations stay out) and its result."""
    import tracemalloc

    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.estimators import TMLE

    frame = _strata_frame(n, strata)
    estimator = TMLE(
        msm=model,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        q_bounds=(-30.0, 30.0),
        random_state=0,
        **options,
    )
    arguments: dict[str, Any] = {
        "outcome": "Y",
        "treatment": "A",
        "treatment_kind": "continuous",
        "covariates": ["W0", "W1", "W2", *(["V"] if strata > 1 else [])],
        **({"strata": ["V"]} if strata > 1 else {}),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(frame, **arguments)
        tracemalloc.start()
        try:
            result = estimator.fit(frame, **arguments).single()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return peak, result


_LAYOUTS: dict[str, tuple[int, dict[str, Any], dict[str, Any]]] = {
    "row-constant": (1, {}, {}),
    "modifier": (1, {"modifiers": ("W1",)}, {}),
    "weight function": (1, {"weights": _DoseWeight(), "weights_kind": "known"}, {}),
    "strata, modifiers": (3, {"modifiers": ("W1", "W2")}, {}),
    "strata, row-constant": (5, {}, {}),
    "fold-wise, modifiers": (
        1,
        {"modifiers": ("W1", "W2")},
        {"cross_fit": True, "targeting_scheme": "fold"},
    ),
}


@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_the_count_matches_the_traced_held_arrays(
    layout: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adding nodes adds what the count's held part says, to within a few percent.

    With a 1 MiB tile the tile passes hold next to nothing, so the growth of the traced peak
    in ``K`` at fixed ``n`` is the held arrays alone: the two node arrays, the by-row design
    and weights, and one stratum's or fold's copy of the by-row arrays with the finiteness mask
    its validation holds. The held arrays read 0.93 (a weight function, whose fine weights span
    the fine nodes only) to 1.003 of the count; the last 0.3% is the node predictions' gather
    chunk, which grows with ``K`` only while a fold fits in one chunk. Dropping the
    stratum term reads 1.26 on the stratified modifier layout.

    The lower bound is wide because the count also holds the workspace of the leverage
    correction. Python 3.11 frees two of its five matrices before the peak, and the growth there
    reads 0.74 to 0.90 of the count.
    """
    import cleverly.fluctuation.node_arms as node_arms
    from cleverly.msm import continuous_msm_memory, msm_layout

    monkeypatch.setattr(node_arms, "TILE_BYTES", 2**20)
    strata, declared, options = _LAYOUTS[layout]
    n = 2_000
    peaks, predicted = [], []
    # At 8 nodes a piece these arrays set the peak in every layout; at 4 the nuisance fits can.
    for nodes in (8, 12):
        model = MSM.linear(doses=(-1.25, 1.25), nodes_per_piece=nodes, **declared)
        peak, result = _traced_peak(n, strata, model, options)
        by_row, weighted = msm_layout(model)
        stratum = int(np.bincount(np.asarray(result.data.strata)).max()) if strata > 1 else 0
        fold = 0
        if options.get("targeting_scheme") == "fold":
            fold = int(np.bincount(np.asarray(result.nuisance.folds.assignment)).max())
        peaks.append(peak)
        predicted.append(
            continuous_msm_memory(
                n,
                len(result.nuisance.msm.arms),
                len(model.terms),
                strata,
                design_by_row=by_row,
                weights_by_row=weighted,
                stratum_rows=stratum,
                fold_rows=fold,
            )
        )
    assert 0.7 < (peaks[1] - peaks[0]) / (predicted[1] - predicted[0]) < 1.01


@pytest.mark.parametrize(
    ("strata", "modifiers"), [(1, ("W0", "W1", "W2")), (5, ("W0", "W1", "W2"))]
)
def test_no_tile_pass_holds_more_than_its_budget(
    strata: int, modifiers: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the default 64 MiB, every tiled pass of a fit over a by-row ``p`` = 8 design stays
    within one tile beside what it returns: the density reading at the nodes, the formed
    targeted values (five strata make their covariate tile 40 wide), the quadrature check and
    the influence curve's projection.

    Before the tiles were sized from the traced arrays, the density reading held 2.8 times the
    budget, the projection 1.1 times and a five-stratum covariate tile 1.5 times (X142 9z).
    """
    import tracemalloc

    import cleverly.fluctuation.node_arms as node_arms
    from cleverly.inference import influence

    budget = node_arms.TILE_BYTES
    held: dict[str, int] = {}

    def traced(owner: Any, name: str, label: str) -> None:
        original = getattr(owner, name)

        def run(*args: Any, **kwargs: Any) -> Any:
            if not tracemalloc.is_tracing():
                return original(*args, **kwargs)
            start, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            out = original(*args, **kwargs)
            _, peak = tracemalloc.get_traced_memory()
            held[label] = max(held.get(label, 0), peak - start)
            return out

        monkeypatch.setattr(owner, name, run)

    traced(tmle_module, "build_submodel", "the density reading")
    traced(node_arms.NodeArms, "materialize", "the formed targeted values")
    traced(tmle_module, "quadrature_shift", "the quadrature check")
    traced(influence, "_tiled_msm_projection", "the influence projection")
    model = MSM.linear(doses=(-1.25, 1.25), nodes_per_piece=8, modifiers=modifiers)
    _, result = _traced_peak(3_000, strata, model, {})
    n, k = result.data.n, result.nuisance.msm.n_arms
    assert set(held) == {
        "the density reading",
        "the formed targeted values",
        "the quadrature check",
        "the influence projection",
    }
    # Only the formed targeted values return an (n, K) array; every other pass returns
    # arrays far smaller than a tile, so it gets the tile alone.
    returned = {"the formed targeted values": 8 * n * k}
    for label, peak in held.items():
        assert peak < budget + returned.get(label, 0), (label, peak / 2**20)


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


# ------------------------------------------------------------------ the Gateaux oracle


class TrueOutcome(WrongOutcome):
    """The law's own outcome regression, so the reported curve is the EIF at ``P_0``."""

    def predict_proba(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        p = q_true(design[:, 0], design[:, 1])
        return np.column_stack([1.0 - p, p])


def integral_beta(link: str, p_w: np.ndarray, q: Any) -> np.ndarray:
    """``beta`` of the integral projection, longhand, by a fixed-step complex Newton.

    No library code: ``q`` is ``Q`` at this function's own 16-node rule, so the complex
    step differentiates through the solve.
    """
    _, da, design, h = _longhand_rule()
    inverse = {"identity": lambda z: z, "log": np.exp, "logit": lambda z: 1 / (1 + np.exp(-z))}
    beta = np.zeros(len(TERMS), dtype=complex)
    for _ in range(60):
        m = inverse[link](design @ beta)
        slope = {"identity": np.ones_like(m), "log": m, "logit": m * (1 - m)}[link]
        score = np.einsum("w,wk,wkj->j", p_w, da[None, :] * h * (q - m), design)
        jacobian = np.einsum("w,wk,wkj,wkl->jl", p_w, da[None, :] * h * slope, design, design)
        beta = beta + np.linalg.solve(jacobian, score)
    return beta


def _longhand_rule() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    inside = EDGES[(EDGES > LOWER) & (EDGES < UPPER)]
    points = np.unique(np.concatenate([[LOWER, UPPER], inside]))
    x, wq = np.polynomial.legendre.leggauss(16)
    a = np.concatenate([0.5 * (r - l) * x + 0.5 * (r + l) for l, r in itertools.pairwise(points)])
    da = np.concatenate([0.5 * (r - l) * wq for l, r in itertools.pairwise(points)])
    w = np.arange(3.0)
    design = np.stack(
        [np.ones((3, a.size)), np.broadcast_to(a, (3, a.size)), np.repeat(w[:, None], a.size, 1)],
        axis=2,
    )
    return a, da, design, 1.0 + 0.3 * a[None, :] + 0.2 * w[:, None]


@pytest.mark.parametrize(
    ("link", "fluctuation"), [("identity", "linear"), ("log", "logistic"), ("logit", "logistic")]
)
def test_the_reported_curve_is_the_integral_functionals_gateaux_derivative(
    monkeypatch: pytest.MonkeyPatch, link: str, fluctuation: str
) -> None:
    """Along ``W`` and ``Y | A, W`` scores the derivative is ``E[IC s]``; along ``A | W``, zero.

    The reported curve is weighted to mean zero over the law rows, so ``E_0[D s]`` is the
    plain mean of ``IC s``.
    """
    result = fit(monkeypatch, link, fluctuation, reference_rule(), outcome=TrueOutcome())
    tol = max(10 * gap(result), 1e-10)
    rows = law_rows()
    a, w, y = rows["A"].to_numpy(), rows["W"].to_numpy(), rows["Y"].to_numpy()
    curve = np.column_stack([result[f"msm[{term}]"].influence_curve for term in TERMS])
    nodes, _, _, _ = _longhand_rule()
    levels = np.arange(3.0)
    q0 = q_true(nodes[None, :], levels[:, None])
    np.testing.assert_allclose(estimate(result), integral_beta(link, P_W, q0).real, atol=tol)

    step = 1e-20
    s_w = (levels - 1.0) ** 2 - np.sum(P_W * (levels - 1.0) ** 2)
    along_w = integral_beta(link, P_W * (1 + 1j * step * s_w), q0).imag / step
    np.testing.assert_allclose(
        (curve * s_w[w.astype(int)][:, None]).mean(axis=0), along_w, atol=tol
    )

    def c(dose: np.ndarray, level: np.ndarray) -> np.ndarray:
        return 0.5 + 0.2 * dose - 0.1 * level

    tilted = q0 + 1j * step * q0 * (1 - q0) * c(nodes[None, :], levels[:, None])
    along_y = integral_beta(link, P_W, tilted).imag / step
    s_y = (y - q_true(a, w)) * c(a, w)
    np.testing.assert_allclose((curve * s_y[:, None]).mean(axis=0), along_y, atol=tol)
    assert np.max(np.abs(along_y)) > 0.05

    e = a**2 * (1 + w)
    p = rows["p"].to_numpy()
    conditional = {k: np.sum((p * e)[w == k]) / np.sum(p[w == k]) for k in range(3)}
    s_a = e - np.array([conditional[int(k)] for k in w])
    np.testing.assert_allclose((curve * s_a[:, None]).mean(axis=0), 0.0, atol=tol)


# ------------------------------------------------------------------ the fit's own rule


def test_on_a_real_fit_the_estimate_is_the_integral_not_the_trapezoid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Implementation witness on a learned fit: its rule's estimate is the targeted ``Q*``'s
    64-node integral projection, and far from the trapezoid on the declared doses.

    Test-only arms ride along with zero weight: the 64-node rule, the doubled rule and the
    declared doses, all read from the same fluctuation.
    """
    from sklearn.linear_model import LogisticRegression

    from cleverly import CausalStudy, MSMProjection
    from cleverly.msm import msm_rule

    doses = (-1.25, -0.4, 0.5, 1.25)
    sizes: dict[str, int] = {}

    def evaluated(self: TMLE, data: Any) -> MSMSet:
        base = msm_rule(self.msm, data, self.density_bins)
        fine = MSMRule.build(doses[0], doses[-1], base.breaks, 32)
        extra = np.concatenate([fine.fine_nodes, base.fine_nodes, doses])
        mass = np.concatenate([fine.fine_mass, np.zeros(base.fine_nodes.size + len(doses))])
        sizes.update(
            coarse=base.nodes.size, fine=fine.fine_nodes.size, doubled=base.fine_nodes.size
        )
        sizes["doubled_mass"] = base.fine_mass  # type: ignore[assignment]
        return MSMSet.evaluate(
            self.msm, data, rule=MSMRule(base.nodes, base.mass, extra, mass, base.breaks)
        )

    monkeypatch.setattr(TMLE, "_msm", evaluated)
    frame, design = _probe_frame(600)
    frame["Y"] = frame["Y"] + 0.8 * np.sin(2.0 * frame["A"])
    result = CausalStudy(frame, design=design).estimate(
        MSMProjection(MSM.linear(doses=doses, modifiers=("W1",))),
        outcome_learner=_SinLearner(),
        treatment_learner=LogisticRegression(max_iter=1000),
        q_bounds=(-30.0, 30.0),
        random_state=0,
    )
    msm = result.nuisance.msm
    fluctuation = result.fluctuations["msm"]
    predictions = result.nuisance.scaler.unscale_levels(fluctuation.targeted.arms.tile())
    k, f, d = sizes["coarse"], sizes["fine"], sizes["doubled"]
    weights = result.data.weights / result.data.weights.mean()
    h = msm.weights_tile(slice(None), kind="clever")

    def project(columns: slice, mass: np.ndarray) -> np.ndarray:
        return solve_projection(
            msm.design_tile(slice(None), columns),
            h[:, columns] * mass[None, :],
            predictions[:, columns],
            weights,
            "identity",
        ).beta

    coarse = estimate_of(result, msm.terms)
    integral = project(
        slice(k, k + f), msm.weights_tile(np.arange(1), kind="fine")[0, :f] / h[0, k : k + f]
    )
    doubled = project(slice(k + f, k + f + d), np.asarray(sizes["doubled_mass"]))
    a = np.asarray(doses)
    trapezoid_mass = np.r_[np.diff(a)[0] / 2, (a[2:] - a[:-2]) / 2, np.diff(a)[-1] / 2]
    trapezoid = project(slice(k + f + d, k + f + d + a.size), trapezoid_mass)
    tol = 10 * float(np.max(np.abs(doubled - coarse))) + 1e-12
    np.testing.assert_allclose(coarse, integral, rtol=0, atol=tol)
    assert np.max(np.abs(trapezoid - integral)) > 50 * tol


def estimate_of(result: Any, terms: tuple[str, ...]) -> np.ndarray:
    return np.array([result[f"msm[{term}]"].psi for term in terms])


class _SinLearner(BaseEstimator):
    """Least squares on ``[1, A, sin 2A, W]``: a learned ``Q`` that is not polynomial in ``A``."""

    def _features(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        return np.column_stack([np.ones(len(x)), x[:, 0], np.sin(2.0 * x[:, 0]), x[:, 1:]])

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _SinLearner:
        self.coef_ = np.linalg.lstsq(self._features(X), np.asarray(y, dtype=float), rcond=None)[0]
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self._features(X) @ self.coef_
