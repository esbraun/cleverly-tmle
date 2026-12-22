r"""The EP learner through the study layer: exactness at the oracle, refusals, folds, records.

``tests/unit/test_ep_exact.py`` pins the debiasing arithmetic on frequency-weighted
populations.  This module runs ``estimate("ep", ...)`` end to end:

- at the oracle learners on :mod:`tests.discrete_law` (and its missing-outcome sibling) with
  a wrong outcome regression, the EP projection equals the truth, and dropping the ``1 / pi``
  or the ``1 / Pi`` the fit reads off the nuisance fit breaks it;
- the curve is ``b - a`` times the scaled contrast, and is clipped to the outcome range with
  ``model=None`` only;
- at a fixed size the EP coefficients solve the projection's efficient estimating equation
  (the replacement for the plan's equality test, which needs a weighted-form projection TMLE
  the engine does not fit with more than one basis column);
- the sieve-size cross-validation is fold-local: flipping the outcomes of one fold leaves that
  fold's curves unchanged, and a mutation that lets the inner refit see the fold moves them;
- outer and inner folds keep clusters whole, and the ensemble's candidates receive the row
  weights in every outer and inner fit;
- every EP refusal raises before any learner runs.
"""

from __future__ import annotations

import importlib
import warnings
from dataclasses import replace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import (
    ATE,
    CausalStudy,
    ConditionalContrast,
    EPMethod,
    PointTreatment,
)
from cleverly.bases import Constant, Cosine, Indicators, Linear, Modifiers, Sieve
from cleverly.data.causal_data import CausalData
from cleverly.effect_curves import EffectCurveResult
from cleverly.estimators import ep
from cleverly.exceptions import CapabilityError, DataError, RefusalReason
from tests import discrete_law as law
from tests import discrete_law_mar as mar
from tests.conftest import OracleMissingness, OracleOutcome, OracleTreatment
from tests.unit._natural_course_support import NeverFit

MODIFIERS = Modifiers(["W"], domains={"W": (0.0, 2.0)})
LEVELS = Modifiers(["W"], levels={"W": (0.0, 1.0, 2.0)})

#: A wrong outcome regression, indexed ``[w, a]``, as in the projection's exact tests.
Q_ERROR = np.array([[0.10, -0.05], [0.15, 0.10], [-0.20, 0.05]])


def wrong(base: Any) -> Any:
    out = type(base)()
    out.q = np.clip(base.q + Q_ERROR, 0.05, 0.95)
    return out


def law_study(frame: pd.DataFrame | None = None, **design: Any) -> CausalStudy:
    return CausalStudy(
        law.frame() if frame is None else frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",), **design),
    )


def oracle(outcome_law: Any = None, dgp: Any = None) -> dict[str, Any]:
    dgp = law.DiscreteLaw() if dgp is None else dgp
    return {
        "outcome_learner": OracleOutcome(dgp if outcome_law is None else outcome_law),
        "treatment_learner": OracleTreatment(dgp),
        "n_folds": 2,
        "random_state": 0,
    }


def never() -> dict[str, Any]:
    NeverFit.calls = 0
    return {"outcome_learner": NeverFit(), "treatment_learner": NeverFit()}


def beta(curve: EffectCurveResult) -> np.ndarray:
    return np.asarray(curve.model.beta) * curve.model.width


def truth(scale: str = "difference") -> np.ndarray:
    q = law.Q_EXACT
    return law.effect_modification_beta(law.P_W, q[:, 1], q[:, 0], scale)


def linear_fit(**overrides: Any) -> EffectCurveResult:
    contrast = ConditionalContrast(MODIFIERS, model=Linear(["W"]))  # type: ignore[arg-type]
    return law_study().identify(contrast).estimate("ep", **overrides)


# ---------------------------------------------------------------- exact at the oracle


class TestExactAtTheOracle:
    def test_the_projection_is_the_truth_at_a_wrong_outcome_regression(self) -> None:
        fit = linear_fit(**oracle(wrong(law.DiscreteLaw())))
        np.testing.assert_allclose(beta(fit), truth(), atol=1e-10)
        assert fit.fitted_method == "ep"
        assert fit.inference_status == "no_interval"

    def test_the_t_learner_at_that_regression_is_off(self) -> None:
        q = wrong(law.DiscreteLaw()).q
        plug_in = law.effect_modification_beta(law.P_W, q[:, 1], q[:, 0], "difference")
        assert np.max(np.abs(plug_in - truth())) > 0.02

    def test_dropping_the_inverse_propensity_breaks_it(self, monkeypatch: Any) -> None:
        pieces = ep._pieces
        monkeypatch.setattr(
            ep, "_pieces", lambda fit: replace(pieces(fit), weight=pieces(fit).rows)
        )
        fit = linear_fit(**oracle(wrong(law.DiscreteLaw())))
        assert np.max(np.abs(beta(fit) - truth())) > 1e-3

    def test_the_saturated_log_ratio_is_the_per_cell_log_crr(self) -> None:
        contrast = ConditionalContrast(LEVELS, scale="log_ratio", model=Indicators("W"))
        fit = law_study().identify(contrast).estimate("ep", **oracle(wrong(law.DiscreteLaw())))
        q = law.Q_EXACT
        np.testing.assert_allclose(
            fit.predict({"W": np.array([0.0, 1.0, 2.0])}), np.log(q[:, 1] / q[:, 0]), atol=1e-10
        )

    @pytest.mark.parametrize("scale", ["difference", "log_ratio"])
    def test_missing_outcomes_read_the_observation_weight(
        self, scale: str, monkeypatch: Any
    ) -> None:
        dgp = mar.DiscreteLaw()
        study = CausalStudy(
            mar.frame(),
            design=PointTreatment(
                outcome="Y", treatment="A", adjustment=("W",), missingness="Delta"
            ),
        )
        basis = Linear(["W"]) if scale == "difference" else Indicators("W")
        modifiers = MODIFIERS if scale == "difference" else LEVELS
        effect = study.identify(ConditionalContrast(modifiers, scale=scale, model=basis))
        kwargs = {**oracle(wrong(dgp), dgp), "missingness_learner": OracleMissingness(dgp)}
        observed = mar.PROBS[:, :, mar.OBSERVED_ONE]
        q = observed / (mar.PROBS[:, :, mar.OBSERVED_ZERO] + observed)
        if scale == "difference":
            expected = law.effect_modification_beta(
                mar.PROBS.sum(axis=(1, 2)), q[:, 1], q[:, 0], scale
            )
            read = beta
        else:
            expected = np.log(q[:, 1] / q[:, 0])

            def read(fit: Any) -> np.ndarray:
                return fit.predict({"W": np.array([0.0, 1.0, 2.0])})

        fit = effect.estimate("ep", **kwargs)
        np.testing.assert_allclose(read(fit), expected, atol=1e-10)
        assert "missing outcomes" in fit.status_reason

        nuisance_type = type(fit.fit.nuisance)
        pieces = ep._pieces

        def without_pi(nuisance_fit: Any) -> Any:
            with monkeypatch.context() as patch:
                patch.setattr(nuisance_type, "bounded_missingness", lambda self, lower: None)
                return pieces(nuisance_fit)

        monkeypatch.setattr(ep, "_pieces", without_pi)
        mutated = effect.estimate("ep", **kwargs)
        if scale == "difference":
            assert np.max(np.abs(read(mutated) - expected)) > 1e-3
        # On the log ratio a basis saturated in W is exact under any weights, so the mutation
        # cannot show there; tests/unit/test_ep_exact.py shows it with V coarser than W.


class TestTheProjectionEquation:
    """Plan 4.3, as the engine allows it (see the module docstring)."""

    @pytest.fixture(scope="class")
    def learned(self) -> tuple[Any, Any]:
        rng = np.random.default_rng(11)
        n = 800
        w = rng.uniform(0, 2, n)
        a = rng.binomial(1, 0.3 + 0.3 * (w > 1))
        y = rng.binomial(1, 0.3 + 0.1 * w + a * (0.1 + 0.15 * np.sin(2 * w)))
        frame = pd.DataFrame({"Y": y, "A": a, "W": w})
        effect = law_study(frame).identify(
            ConditionalContrast(MODIFIERS, model=Linear(["W"]))  # type: ignore[arg-type]
        )
        kwargs = {
            "outcome_learner": LogisticRegression(),
            "treatment_learner": LogisticRegression(),
            "n_folds": 3,
            "random_state": 0,
        }
        return effect.estimate("ep", **kwargs), effect.estimate(**kwargs)

    def test_the_ep_coefficients_solve_the_efficient_estimating_equation(
        self, learned: Any
    ) -> None:
        fit, _ = learned
        pieces = ep._pieces(fit.fit.nuisance_fit)
        phi = fit.model.design({"W": fit.fit.data.covariates[:, 0]})
        debiased = fit.fit.debiasing
        coef = np.asarray(fit.model.beta)
        sign = (pieces.treatment == 1.0).astype(float) - (pieces.treatment == 0.0).astype(float)
        fitted = np.where(pieces.treatment == 1.0, debiased.targeted_t, debiased.targeted_r)
        residual = pieces.weight * sign * (pieces.y - fitted)
        plug_in = debiased.contrast - phi @ coef
        # The two parts of the projection's efficient influence curve, at the EP fit.
        assert np.max(np.abs(phi.T @ residual / pieces.y.size)) < 1e-10
        assert np.max(np.abs(phi.T @ plug_in / pieces.y.size)) < 1e-10

    def test_the_ep_and_tmle_projections_agree_closely(self, learned: Any) -> None:
        fit, tmle = learned
        np.testing.assert_allclose(
            beta(fit), [estimate.psi for estimate in tmle.estimates.values()], atol=0.02
        )

    def test_at_the_oracle_they_agree_exactly(self) -> None:
        contrast = ConditionalContrast(MODIFIERS, model=Linear(["W"]))  # type: ignore[arg-type]
        effect = law_study().identify(contrast)
        dgp = law.DiscreteLaw()
        fit = effect.estimate("ep", **oracle(wrong(dgp)))
        tmle = effect.estimate(
            outcome_learner=OracleOutcome(wrong(dgp)),
            treatment_learner=OracleTreatment(dgp),
            cross_fit=False,
            random_state=0,
        )
        np.testing.assert_allclose(
            beta(fit), [estimate.psi for estimate in tmle.estimates.values()], atol=1e-10
        )


# ---------------------------------------------------------------- scale, clip, records


class ConstantRegressor(RegressorMixin, BaseEstimator):
    """A final learner whose prediction is a declared constant on the scaled outcome."""

    def __init__(self, value: float = 5.0) -> None:
        self.value = value

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> ConstantRegressor:
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.full(len(X), self.value)


class TestTheOutcomeScale:
    def test_the_curve_is_b_minus_a_times_the_scaled_contrast(self) -> None:
        frame = law.frame()
        frame["Y"] = -2.0 + 7.0 * frame["Y"]
        contrast = ConditionalContrast(MODIFIERS, model=Linear(["W"]))  # type: ignore[arg-type]
        fit = (
            law_study(frame)
            .identify(contrast)
            .estimate("ep", q_bounds=(-2.0, 5.0), **oracle(wrong(law.DiscreteLaw())))
        )
        assert fit.model.width == pytest.approx(7.0)
        np.testing.assert_allclose(beta(fit), 7.0 * truth(), atol=1e-9)
        np.testing.assert_allclose(np.asarray(fit.model.beta), truth(), atol=1e-10)
        new = {"W": np.array([0.0, 2.0])}
        np.testing.assert_allclose(
            fit.predict(new), 7.0 * (law.EFFECT_MODIFICATION_DESIGN[[0, 2]] @ truth()), atol=1e-9
        )

    def test_model_none_clips_to_the_outcome_range(self) -> None:
        effect = law_study().identify(ConditionalContrast(MODIFIERS))
        fit = effect.estimate(
            "ep",
            sieve=Sieve(Linear(["W"]), size=1),
            final_learner=ConstantRegressor(5.0),
            **oracle(),
        )
        np.testing.assert_allclose(fit.predict({"W": np.array([0.5, 1.5])}), 1.0)
        assert fit.clipped_share == 1.0
        assert fit.model.raw({"W": np.array([0.5])})[0] == pytest.approx(5.0)
        assert "final learner" in fit.status_reason

    def test_a_projection_is_not_clipped(self) -> None:
        fit = linear_fit(**oracle())
        assert not fit.model.clip
        assert fit.clipped_share == 0.0


class TestTheRecords:
    @pytest.fixture(scope="class")
    def cv_fit(self) -> EffectCurveResult:
        frame = continuous_frame(400, seed=2)
        effect = law_study(frame).identify(ConditionalContrast(MODIFIERS))
        return effect.estimate(
            "ep",
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            sieve=Sieve(Cosine(["W"], 3)),
            n_folds=3,
            random_state=0,
        )

    def test_the_sieve_record(self, cv_fit: EffectCurveResult) -> None:
        record = cv_fit.sieve
        assert record.mode == "cv"
        assert record.sizes == (1, 2, 3)
        assert len(record.cv_risks) == 3
        assert record.chosen == record.sizes[int(np.argmin(record.cv_risks))]
        assert len(record.inner_seeds) == 3
        assert len(set(record.inner_seeds)) == 3

    def test_the_label_is_experimental_with_the_cv_reason(self, cv_fit: EffectCurveResult) -> None:
        assert cv_fit.status == "experimental"
        assert "cross-validation" in cv_fit.status_reason

    def test_the_curve_refuses_an_interval(self, cv_fit: EffectCurveResult) -> None:
        with pytest.raises(CapabilityError) as caught:
            cv_fit.predict({"W": np.array([1.0])}, interval=True)
        assert caught.value.refusal == ep.EP_INTERVAL_REFUSAL

    def test_the_score_report(self, cv_fit: EffectCurveResult) -> None:
        scores = cv_fit.diagnostics.score_equations()
        assert isinstance(scores, ep.DebiasingScores)
        assert scores.max_after < 1e-8
        assert len(scores.features) == cv_fit.sieve.chosen + 1
        assert list(scores.to_frame().columns) == ["feature", "before", "after"]

    def test_the_summary_names_the_method_and_the_missing_interval(
        self, cv_fit: EffectCurveResult
    ) -> None:
        text = " ".join(str(cv_fit.summary()).split())
        assert "EP learner" in text
        assert "interval" in text
        assert "published theory does not cover a sieve size chosen by cross-validation" in text
        assert "validation study of its kind" not in text

    def test_persistence(self, cv_fit: EffectCurveResult, tmp_path: Any) -> None:
        path = tmp_path / "curve.joblib"
        cv_fit.save(path)
        loaded = cleverly.load(path)
        new = {"W": np.array([0.1, 0.9, 1.7])}
        np.testing.assert_array_equal(loaded.predict(new), cv_fit.predict(new))


def test_the_outer_nuisance_warnings_reach_the_curve_and_its_summary() -> None:
    frame = continuous_frame(300, seed=1)
    frame["A"] = (frame["W"] > 0.3).astype(int)
    frame.loc[frame.index[:6], "A"] = 0
    effect = law_study(frame).identify(ConditionalContrast(MODIFIERS))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = effect.estimate(
            "ep",
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            sieve=Sieve(Cosine(["W"], 3), size=2),
            random_state=0,
        )
    categories = {record.category for record in fit.fit_warnings}
    assert "PositivityWarning" in categories
    assert {r.category for r in fit.fit.nuisance_fit.fit_warnings} <= categories
    assert "truncation bounds" in str(fit.summary())


def continuous_frame(n: int, *, seed: int, clusters: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.uniform(0, 2, n)
    a = rng.binomial(1, 0.3 + 0.3 * (w > 1))
    y = rng.binomial(1, 0.2 + 0.2 * w + a * 0.2 * np.cos(2 * w))
    frame = pd.DataFrame({"Y": y.astype(float), "A": a, "W": w})
    if clusters is not None:
        frame["cluster"] = rng.integers(0, clusters, n)
    return frame


# ---------------------------------------------------------------- fold locality


class CurveSpy:
    """Records every curve the EP fit computes, in call order."""

    def __init__(self, monkeypatch: Any) -> None:
        self.betas: list[np.ndarray] = []
        self.curves: list[Any] = []
        self.training: list[Any] = []
        curve_at = ep.EPEstimator._curve_at
        nuisances = ep.EPEstimator._nuisances
        spy = self

        def recording_curve(self: Any, nuisance_fit: Any, size: int, *state: Any) -> Any:
            curve, debiased = curve_at(self, nuisance_fit, size, *state)
            spy.betas.append(np.asarray(curve.beta).copy())
            spy.curves.append(curve)
            return curve, debiased

        def recording_nuisances(self: Any, data: CausalData, **changes: Any) -> Any:
            fitted = nuisances(self, data, **changes)
            spy.training.append((data, fitted))
            return fitted

        monkeypatch.setattr(ep.EPEstimator, "_curve_at", recording_curve)
        monkeypatch.setattr(ep.EPEstimator, "_nuisances", recording_nuisances)


def cv_estimate(
    frame: pd.DataFrame, *, scale: str = "difference", **design: Any
) -> EffectCurveResult:
    effect = law_study(frame, **design).identify(ConditionalContrast(MODIFIERS, scale=scale))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return effect.estimate(
            "ep",
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            sieve=Sieve(Cosine(["W"], 3)),
            n_folds=3,
            random_state=0,
        )


class TestTheCrossValidationIsFoldLocal:
    SIZES = 3

    def fold_betas(self, frame: pd.DataFrame, monkeypatch: Any) -> tuple[list[Any], np.ndarray]:
        with monkeypatch.context() as patch:
            spy = CurveSpy(patch)
            fit = cv_estimate(frame)
        assignment = np.asarray(fit.fit.nuisance.folds.assignment)
        return spy.betas, assignment

    def flipped(self, frame: pd.DataFrame, assignment: np.ndarray, fold: int) -> pd.DataFrame:
        out = frame.copy()
        at = assignment == fold
        out.loc[at, "Y"] = 1.0 - out.loc[at, "Y"]
        return out

    def test_flipping_a_fold_leaves_that_folds_curves_unchanged(self, monkeypatch: Any) -> None:
        frame = continuous_frame(450, seed=5)
        before, assignment = self.fold_betas(frame, monkeypatch)
        after, again = self.fold_betas(self.flipped(frame, assignment, 0), monkeypatch)
        np.testing.assert_array_equal(assignment, again)
        size = self.SIZES
        for index in range(size):
            np.testing.assert_allclose(after[index], before[index], atol=1e-12)
        moved = [np.max(np.abs(after[i] - before[i])) for i in range(size, 3 * size)]
        assert min(moved) > 1e-4

    def test_an_inner_refit_that_sees_the_fold_moves_them(self, monkeypatch: Any) -> None:
        monkeypatch.setattr(CausalData, "subset", lambda self, index: self)
        frame = continuous_frame(450, seed=5)
        before, assignment = self.fold_betas(frame, monkeypatch)
        after, _ = self.fold_betas(self.flipped(frame, assignment, 0), monkeypatch)
        assert np.max(np.abs(after[0] - before[0])) > 1e-4


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_the_cv_risks_are_the_held_out_weighted_one_step_risks(
    scale: str, monkeypatch: Any
) -> None:
    """Each size's risk, recomputed by hand from the fold curves and the outer pseudo-outcomes.

    Evaluating a fold's curves on its training rows, swapping ``D_t`` and ``D_r``, or dropping
    the row weights from the risk each moves the table (M2 of the PR-b review).
    """
    from cleverly.effect_curves import _pseudo_outcomes

    frame = continuous_frame(450, seed=11)
    frame["w"] = np.random.default_rng(3).uniform(0.2, 3.0, len(frame))
    spy = CurveSpy(monkeypatch)
    fit = cv_estimate(frame, scale=scale, weights="w")
    outer = spy.training[0][1]
    config = outer.config
    _, _, d_t, d_r = _pseudo_outcomes(
        outer.nuisance,
        fit.fit.data,
        tuple(outer.nuisance.effect_modification.pair),
        g_bounds=tuple(config.g_bounds),
        missingness_bound=float(config.missingness_bound),
    )
    assignment = np.asarray(outer.nuisance.folds.assignment)
    weights = np.asarray(fit.fit.data.weights, dtype=float)
    assert np.ptp(weights) > 1.0
    w_column = frame["W"].to_numpy()
    sizes = TestTheCrossValidationIsFoldLocal.SIZES
    totals = np.zeros(sizes)
    for position, fold in enumerate(np.unique(assignment)):
        held = assignment == fold
        for index in range(sizes):
            theta = spy.curves[position * sizes + index].predict({"W": w_column[held]})
            if scale == "difference":
                loss = theta**2 - 2.0 * theta * (d_t[held] - d_r[held])
            else:
                loss = (d_t[held] + d_r[held]) * np.log1p(np.exp(theta)) - d_t[held] * theta
            totals[index] += np.sum(weights[held] * loss)
    np.testing.assert_allclose(fit.sieve.cv_risks, totals / weights.sum(), rtol=0, atol=1e-12)


class TestClustersStayWhole:
    def clusters_whole(self, assignment: np.ndarray, cluster: np.ndarray) -> bool:
        return all(np.unique(assignment[cluster == c]).size == 1 for c in np.unique(cluster))

    def test_outer_and_inner_folds_keep_clusters_whole(self, monkeypatch: Any) -> None:
        frame = continuous_frame(400, seed=7, clusters=60)
        spy = CurveSpy(monkeypatch)
        cv_estimate(frame, cluster="cluster")
        assert len(spy.training) == 1 + 3
        for data, fitted in spy.training:
            assert data.cluster is not None
            assignment = np.asarray(fitted.nuisance.folds.assignment)
            assert self.clusters_whole(assignment, np.asarray(data.cluster))

    def test_a_row_split_breaks_a_cluster(self, monkeypatch: Any) -> None:
        tmle = importlib.import_module("cleverly.estimators.tmle")
        make_folds = tmle.make_folds

        def by_row(*args: Any, cluster: Any = None, **kwargs: Any) -> Any:
            return make_folds(*args, cluster=None, **kwargs)

        monkeypatch.setattr(tmle, "make_folds", by_row)
        frame = continuous_frame(400, seed=7, clusters=60)
        spy = CurveSpy(monkeypatch)
        cv_estimate(frame, cluster="cluster")
        assert spy.training
        assert not all(
            self.clusters_whole(np.asarray(f.nuisance.folds.assignment), np.asarray(d.cluster))
            for d, f in spy.training
        )


# ---------------------------------------------------------------- row weights


def compressed() -> pd.DataFrame:
    """:func:`tests.discrete_law.frame` with each support point once, its count as its weight."""
    frame = law.frame()
    return frame.groupby(["W", "A", "Y"], as_index=False).size().rename(columns={"size": "n"})


@pytest.mark.filterwarnings("ignore::cleverly.exceptions.WeightingWarning")
@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_frequency_weights_equal_replicated_rows(scale: str) -> None:
    """Integer row weights fit the same curve as the rows repeated (M1 of the PR-b review).

    The oracle learners ignore the folds, so the 12-row weighted frame and the 1,000-row
    replicated frame carry the same nuisances at the same rows.  Each EP use of the weights
    (the debiasing weight, the final stage) changes the weighted fit alone if it is dropped.
    """
    contrast = ConditionalContrast(MODIFIERS, scale=scale, model=Linear(["W"]))  # type: ignore[arg-type]
    settings = {**oracle(wrong(law.DiscreteLaw())), "g_bounds": (0.01, 0.99)}
    replicated = law_study().identify(contrast).estimate("ep", **settings)
    weighted = law_study(compressed(), weights="n").identify(contrast).estimate("ep", **settings)
    assert weighted.fit.data.n == 12
    np.testing.assert_allclose(beta(weighted), beta(replicated), rtol=0, atol=1e-10)


@pytest.mark.filterwarnings("ignore::cleverly.exceptions.WeightingWarning")
@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
@pytest.mark.parametrize("drop", ["debiasing", "final stage"])
def test_dropping_a_row_weight_breaks_the_equality(scale: str, drop: str, monkeypatch: Any) -> None:
    """The deliberate-mutation control of :func:`test_frequency_weights_equal_replicated_rows`."""
    pieces = ep._pieces
    if drop == "debiasing":

        def mutated(fit: Any) -> Any:
            out = pieces(fit)
            return replace(out, weight=out.weight / out.rows)
    else:

        def mutated(fit: Any) -> Any:
            out = pieces(fit)
            return replace(out, rows=np.ones_like(out.rows))

    contrast = ConditionalContrast(MODIFIERS, scale=scale, model=Linear(["W"]))  # type: ignore[arg-type]
    settings = {**oracle(wrong(law.DiscreteLaw())), "g_bounds": (0.01, 0.99)}
    replicated = law_study().identify(contrast).estimate("ep", **settings)
    monkeypatch.setattr(ep, "_pieces", mutated)
    weighted = law_study(compressed(), weights="n").identify(contrast).estimate("ep", **settings)
    assert np.max(np.abs(beta(weighted) - beta(replicated))) > 1e-3


# ---------------------------------------------------------------- ensemble weights


class WeightSpy(RegressorMixin, BaseEstimator):
    """A regression candidate that records the ``sample_weight`` each of its fits receives."""

    seen: ClassVar[list[Any]] = []

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> WeightSpy:
        WeightSpy.seen.append(None if sample_weight is None else np.array(sample_weight))
        self.fitted_ = LinearRegression().fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X: Any) -> Any:
        return self.fitted_.predict(X)


class TreatmentWeightSpy(BaseEstimator):
    """A treatment learner that records the ``sample_weight`` each of its fits receives."""

    seen: ClassVar[list[Any]] = []

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> TreatmentWeightSpy:
        TreatmentWeightSpy.seen.append(None if sample_weight is None else np.array(sample_weight))
        self.fitted_ = LogisticRegression().fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.fitted_.classes_
        return self

    def predict_proba(self, X: Any) -> Any:
        return self.fitted_.predict_proba(X)


def weighted_spy_fit() -> EffectCurveResult:
    frame = continuous_frame(300, seed=9)
    frame["Y"] = np.clip(0.5 * frame["Y"] + 0.5 * frame["W"] / 2.0, 0.0, 1.0)
    frame["w"] = np.random.default_rng(1).uniform(0.5, 2.0, len(frame))
    effect = law_study(frame, weights="w").identify(ConditionalContrast(MODIFIERS))
    WeightSpy.seen.clear()
    TreatmentWeightSpy.seen.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return effect.estimate(
            "ep",
            outcome_learner=WeightSpy(),
            treatment_learner=TreatmentWeightSpy(),
            q_bounds=(0.0, 1.0),
            sieve=Sieve(Cosine(["W"], 2)),
            n_folds=2,
            random_state=0,
        )


def every_fit_weighted(seen: list[Any]) -> bool:
    return all(weights is not None and np.ptp(weights) > 0.5 for weights in seen)


def test_the_row_weights_reach_every_outer_and_inner_fit() -> None:
    fit = weighted_spy_fit()
    # Two outer folds, then two training folds each refitted on five inner folds.
    assert len(WeightSpy.seen) == 2 + 2 * 5
    assert len(TreatmentWeightSpy.seen) == 2 + 2 * 5
    assert every_fit_weighted(WeightSpy.seen)
    assert every_fit_weighted(TreatmentWeightSpy.seen)
    assert "observation weights" in fit.status_reason


def test_stripping_the_weights_is_seen(monkeypatch: Any) -> None:
    """The deliberate-mutation control: a nuisance fit that drops ``sample_weight``."""
    nuisance = importlib.import_module("cleverly.estimators._nuisance")
    fit_learner = nuisance.fit_learner

    def unweighted(learner: Any, x: Any, y: Any, sample_weight: Any = None, **kwargs: Any) -> Any:
        return fit_learner(learner, x, y, None, **kwargs)

    monkeypatch.setattr(nuisance, "fit_learner", unweighted)
    weighted_spy_fit()
    assert not every_fit_weighted(WeightSpy.seen)
    assert not every_fit_weighted(TreatmentWeightSpy.seen)


# ---------------------------------------------------------------- refusals before any learner


class TestRefusalsBeforeAnyLearner:
    def refuses(self, effect: Any, match: str, **overrides: Any) -> CapabilityError:
        with pytest.raises(CapabilityError, match=match) as caught:
            effect.estimate("ep", **never(), **overrides)
        assert NeverFit.calls == 0
        return caught.value

    def test_ep_is_available_for_a_conditional_contrast(self) -> None:
        for contrast in (
            ConditionalContrast(MODIFIERS),
            ConditionalContrast(MODIFIERS, model=Linear(["W"])),
        ):  # type: ignore[arg-type]
            methods = {m.name: m for m in law_study().identify(contrast).available_methods()}
            assert methods["ep"].available

    def test_r11_another_estimand(self) -> None:
        methods = {m.name: m for m in law_study().identify(ATE()).available_methods()}
        assert methods["ep"].refusal.reason is RefusalReason.DIFFERENT_ESTIMAND

    def test_r1_an_interval_setting(self) -> None:
        from cleverly.methods import Inference, MethodConfigurationError

        with pytest.raises(MethodConfigurationError, match="without confidence intervals"):
            EPMethod(inference=replace(Inference(), alpha=0.1))

    def test_a_cv_sized_model(self) -> None:
        effect = law_study().identify(ConditionalContrast(MODIFIERS, model=Sieve(Cosine(["W"], 3))))
        self.refuses(effect, "cross-validation")

    def test_two_bases(self) -> None:
        effect = law_study().identify(ConditionalContrast(MODIFIERS, model=Linear(["W"])))  # type: ignore[arg-type]
        error = self.refuses(effect, "two bases", sieve=Sieve(Cosine(["W"], 3), size=2))
        assert error.refusal.reason is RefusalReason.INVALID_DECLARATION

    def test_a_final_learner_with_a_model(self) -> None:
        effect = law_study().identify(ConditionalContrast(MODIFIERS, model=Linear(["W"])))  # type: ignore[arg-type]
        error = self.refuses(effect, "projection onto that model", final_learner=LinearRegression())
        assert error.refusal.reason is RefusalReason.INVALID_DECLARATION

    def test_a_regressor_as_the_log_ratio_final_learner(self) -> None:
        effect = law_study().identify(ConditionalContrast(MODIFIERS, scale="log_ratio"))
        error = self.refuses(
            effect, "weighted log loss on two labels", final_learner=LinearRegression()
        )
        assert error.refusal == ep.EP_RATIO_LEARNER_API_REFUSAL
        assert error.refusal.reason is RefusalReason.INVALID_DECLARATION

    @pytest.mark.parametrize(
        "setting",
        [
            {"cross_fit": False},
            {"repeats": 2},
            {"cv_evaluation": True},
            {"target_weights": True},
            {"max_iter": 5},
        ],
    )
    def test_settings_the_ep_fit_does_not_read(self, setting: dict[str, Any]) -> None:
        from cleverly.methods import MethodConfigurationError

        effect = law_study().identify(ConditionalContrast(MODIFIERS))
        with pytest.raises(MethodConfigurationError, match="EPMethod does not read") as caught:
            effect.estimate("ep", **never(), **setting)
        assert NeverFit.calls == 0
        assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION

    def test_a_default_sieve_needs_a_domain(self) -> None:
        effect = law_study().identify(ConditionalContrast(Modifiers(["W"])))
        with pytest.raises(CapabilityError) as caught:
            effect.estimate("ep", **never())
        assert NeverFit.calls == 0
        assert "domain" in str(caught.value)

    @pytest.mark.parametrize("size", [9, lambda n: 9], ids=["fixed", "schedule"])
    def test_a_size_above_the_family(self, size: Any) -> None:
        effect = law_study().identify(ConditionalContrast(MODIFIERS))
        error = self.refuses(effect, "at most 4", sieve=Sieve(Cosine(["W"], 4), size=size))
        assert error.refusal.reason is RefusalReason.INVALID_DECLARATION

    def test_a_collinear_member(self) -> None:
        effect = law_study().identify(ConditionalContrast(MODIFIERS))
        with pytest.raises(DataError, match="collinear"):
            effect.estimate("ep", **never(), sieve=Sieve(Cosine(["W"], 4), size=4))
        assert NeverFit.calls == 0

    def test_the_constant_member_is_the_ate(self) -> None:
        contrast = ConditionalContrast(MODIFIERS, model=Constant())  # type: ignore[arg-type]
        fit = law_study().identify(contrast).estimate("ep", **oracle(wrong(law.DiscreteLaw())))
        assert beta(fit)[0] == pytest.approx(law.TRUTH["ate"], abs=1e-10)


# ---------------------------------------------------------------- the support label

#: The composition every registered EP study measured.
MEASURED = {
    "declared_learner": False,
    "weighted": False,
    "clustered": False,
    "missing": False,
    "by_arm": True,
    "arms": 2,
    "known_mechanism": False,
    "measured_rule": True,
    "n_folds": 5,
}


class TestTheSupportLabel:
    """``ep_status`` reads supported only on a configuration a registered study measured."""

    MEASURED_CASES = sorted(
        (scale, mode, target, outcome)
        for (scale, mode, target), outcomes in ep.EP_MEASURED.items()
        for outcome in outcomes
    )

    @pytest.mark.parametrize(("scale", "mode", "target", "outcome"), MEASURED_CASES)
    def test_a_measured_configuration_is_supported(
        self, scale: str, mode: str, target: str, outcome: str
    ) -> None:
        label, reason = ep.ep_status(
            scale=scale, mode=mode, target=target, outcome=outcome, **MEASURED
        )
        assert label == "supported"
        assert f"The registered {ep.EP_MEASURED[(scale, mode, target)][outcome]} study" in reason
        assert f"on a {outcome} outcome" in reason
        assert "no interval" in reason

    def test_an_unmeasured_outcome_type_is_experimental(self) -> None:
        """X159-F1: ep-crr drew a binary outcome only, and no study drew another for it."""
        label, reason = ep.ep_status(
            scale="log_ratio", mode="schedule", target="curve", outcome="continuous", **MEASURED
        )
        assert label == "experimental"
        assert (
            "The registered ep-crr study measures this configuration on a binary outcome only, "
            "and this outcome is continuous." in reason
        )

    def test_ep_outcome_types_returned_both_difference_configurations(self) -> None:
        """X159: the binary curve and the continuous fixed size read supported on its evidence."""
        assert ep.EP_MEASURED[("difference", "schedule", "curve")] == {
            "continuous": "ep-cate",
            "binary": "ep-outcome-types",
        }
        assert ep.EP_MEASURED[("difference", "fixed", "projection")] == {
            "binary": "ep-cate",
            "continuous": "ep-outcome-types",
        }
        assert ep.EP_MEASURED[("log_ratio", "schedule", "curve")] == {"binary": "ep-crr"}

    @pytest.mark.parametrize(
        ("change", "words"),
        [
            ({"declared_learner": True}, "final learner"),
            ({"weighted": True}, "observation weights"),
            ({"clustered": True}, "clusters"),
            ({"missing": True}, "missing outcomes"),
            ({"by_arm": False}, "pools the arms"),
            ({"arms": 3}, "more than two arms"),
            ({"known_mechanism": True}, "declared treatment probabilities"),
        ],
    )
    def test_one_unmeasured_setting_leaves_the_label(
        self, change: dict[str, Any], words: str
    ) -> None:
        label, reason = ep.ep_status(
            scale="difference",
            mode="schedule",
            target="curve",
            outcome="continuous",
            **(MEASURED | change),
        )
        assert label == "experimental"
        assert words in reason

    @pytest.mark.parametrize(
        ("scale", "mode", "target", "words"),
        [
            ("difference", "cv", "curve", "cross-validation"),
            ("log_ratio", "cv", "curve", "cross-validation"),
            ("log_ratio", "fixed", "curve", "efficient score"),
            ("log_ratio", "fixed", "projection", "efficient score"),
            ("difference", "fixed", "curve", "model=None at a fixed size"),
        ],
    )
    def test_an_unmeasured_configuration_is_experimental(
        self, scale: str, mode: str, target: str, words: str
    ) -> None:
        label, reason = ep.ep_status(
            scale=scale, mode=mode, target=target, outcome="binary", **MEASURED
        )
        assert label == "experimental"
        assert words in reason

    def test_every_measuring_study_is_registered(self) -> None:
        from cleverly._support_rows import EXEMPT_STUDIES
        from tests.studies.evidence.registry import registered

        slugs = {record.slug for record in registered()}
        studies = {study for outcomes in ep.EP_MEASURED.values() for study in outcomes.values()}
        assert studies <= slugs & set(EXEMPT_STUDIES)

    def test_a_fit_reads_its_label_through_the_study_layer(self) -> None:
        settings = {
            "outcome_learner": LogisticRegression(),
            "treatment_learner": LogisticRegression(),
            "n_folds": 5,
            "random_state": 0,
        }
        schedule = Sieve(Cosine(["W"], 6), size=ep.measured_schedule)
        # The law's outcome is binary: ep-crr measured the log-ratio curve on one, and
        # ep-outcome-types the difference curve, which ep-cate drew continuous (X159-F1).
        # 999 rows: the measured schedule's 2 terms per component, which the law's three
        # modifier values can carry (X159-F3: only that schedule reads supported).
        rows = law.frame().iloc[:999]
        ratio = law_study(rows).identify(ConditionalContrast(MODIFIERS, scale="log_ratio"))
        difference = law_study(rows).identify(ConditionalContrast(MODIFIERS))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            by_arm = ratio.estimate("ep", sieve=schedule, outcome_by_arm=True, **settings)
            pooled = ratio.estimate("ep", sieve=schedule, **settings)
            binary_difference = difference.estimate(
                "ep", sieve=schedule, outcome_by_arm=True, **settings
            )
        assert by_arm.status == "supported"
        assert pooled.status == "experimental"
        assert binary_difference.status == "supported", binary_difference.status_reason
        # The outcome type reaches the label: the binary curve cites the study that drew it.
        assert "ep-outcome-types study" in binary_difference.status_reason
        assert "on a binary outcome" in binary_difference.status_reason

    def test_a_continuous_difference_curve_reads_supported_through_the_study_layer(self) -> None:
        """The other half of the X159-F1 witness: ep-cate's own outcome type reads supported."""
        rng = np.random.default_rng(3)
        w = rng.uniform(0.0, 2.0, 600)
        a = rng.binomial(1, 0.3 + 0.2 * w)
        frame = pd.DataFrame({"W": w, "A": a, "Y": 0.5 * w + a * (1 + w) + rng.normal(size=600)})
        effect = law_study(frame).identify(ConditionalContrast(MODIFIERS))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            curve = effect.estimate(
                "ep",
                sieve=Sieve(Cosine(["W"], 6), size=ep.measured_schedule),
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                outcome_by_arm=True,
                q_bounds=(-6.0, 10.0),
                n_folds=5,
                random_state=0,
            )
        assert curve.status == "supported", curve.status_reason
        assert "ep-cate study" in curve.status_reason

    def test_a_narrow_bound_makes_the_curve_experimental(self) -> None:
        """The pseudo-outcomes divide by the propensity truncated at ``g_bounds`` (X182-F5)."""
        settings = {
            "outcome_learner": LogisticRegression(),
            "treatment_learner": LogisticRegression(),
            "n_folds": 5,
            "random_state": 0,
            "outcome_by_arm": True,
        }
        schedule = Sieve(Cosine(["W"], 6), size=ep.measured_schedule)
        effect = law_study(law.frame().iloc[:999]).identify(ConditionalContrast(MODIFIERS))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            narrow = effect.estimate("ep", sieve=schedule, g_bounds=0.3, **settings)
        assert narrow.status == "experimental"
        assert "truncated at g_bounds=(0.3, 0.7)" in narrow.status_reason

    @pytest.mark.parametrize(("folds", "label"), [(4, "experimental"), (5, "supported")])
    def test_the_fold_count_reaches_the_label(self, folds: int, label: str) -> None:
        """One fold short of the studies' count reads experimental with both numbers."""
        assert ep.EP_MEASURED_FOLDS == 5
        effect = law_study(law.frame().iloc[:999]).identify(
            ConditionalContrast(MODIFIERS, scale="log_ratio")
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            curve = effect.estimate(
                "ep",
                sieve=Sieve(Cosine(["W"], 6), size=ep.measured_schedule),
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(),
                outcome_by_arm=True,
                n_folds=folds,
                random_state=0,
            )
        assert curve.status == label
        shortfall = (
            "The fit's split has 4 folds; the registered EP studies measured no fewer than 5."
        )
        assert (curve.status_reason == shortfall) is (label == "experimental")

    def test_the_fold_floor_is_the_smallest_count_of_the_studies(self) -> None:
        from tests.studies import ep_cate, ep_crr, ep_outcome_types

        counts = {ep_cate.OUTER_FOLDS, ep_crr.OUTER_FOLDS, ep_outcome_types.OUTER_FOLDS}
        assert counts == {ep.EP_MEASURED_FOLDS}

    def test_an_in_sample_fit_is_experimental(self) -> None:
        label, reason = ep.ep_status(
            scale="log_ratio",
            mode="schedule",
            target="curve",
            outcome="binary",
            **(MEASURED | {"n_folds": 1}),
        )
        assert label == "experimental"
        assert reason == (
            "The nuisances are fitted in sample, and the registered EP studies cross-fit."
        )


class TestTheMeasuredSchedule:
    """X159-F3: only the schedule ep-cate and ep-crr ran reads supported."""

    def test_the_library_schedule_is_the_studies_schedule(self) -> None:
        from tests.studies.ep_cate import schedule

        for n in (200, 999, 1_000, 1_999, 2_000, 4_000, 7_999, 8_000, 100_000):
            assert ep.measured_schedule(n) == schedule(n)
        assert [ep.measured_schedule(n) for n in ep.EP_MEASURED_SCHEDULE_N] == [3, 4, 5]

    @pytest.mark.parametrize(
        ("size", "follows"),
        [
            (ep.measured_schedule, True),
            (lambda n: ep.measured_schedule(n), True),
            (((0, 2), (1_000, 3), (2_000, 4), (4_000, 5)), True),
            (lambda n: 5, False),
            (lambda n: 0, False),
            (lambda n: 3, False),
            (lambda n: ep.measured_schedule(n) + 1, False),
            (((1_000, 3), (2_000, 4)), False),
            # Right at the studies' sizes and wrong at the fit's own n.
            (lambda n: ep.measured_schedule(n) if n in (1_000, 2_000, 4_000) else 2, False),
            # A schedule that fails at a size the check reads is not the measured one.
            (lambda n: {1_500: 3}[n], False),
        ],
    )
    def test_a_schedule_follows_the_measured_one_only_at_every_size(
        self, size: Any, follows: bool
    ) -> None:
        sieve = Sieve(Cosine(["W"], 6), size=size)
        assert ep.follows_measured_schedule(sieve, 1_500) is follows

    def test_another_schedule_reads_experimental_with_the_measured_one_named(self) -> None:
        key = ("difference", "schedule", "curve")
        base = dict(zip(("scale", "mode", "target"), key, strict=True))
        base = {**base, **MEASURED, "outcome": next(iter(ep.EP_MEASURED[key]))}
        assert ep.ep_status(**base)[0] == "supported"
        label, reason = ep.ep_status(**{**base, "measured_rule": False})
        assert label == "experimental"
        assert "3 + floor(log2(n / 1000))" in reason

    @pytest.mark.parametrize("mode", ["schedule", "fixed"])
    def test_a_supported_reason_names_what_the_key_leaves_out(self, mode: str) -> None:
        """The key holds neither the sieve family nor n, so the claim says it rests on theory."""
        key = next(k for k in ep.EP_MEASURED if k[1] == mode)
        base = dict(zip(("scale", "mode", "target"), key, strict=True))
        label, reason = ep.ep_status(**base, **MEASURED, outcome=next(iter(ep.EP_MEASURED[key])))
        assert label == "supported"
        assert "the sieve family, the modifiers, the law and n are not in the key" in reason

    def test_a_constant_schedule_reads_experimental_through_the_study_layer(self) -> None:
        rng = np.random.default_rng(3)
        w = rng.uniform(0.0, 2.0, 600)
        a = rng.binomial(1, 0.3 + 0.2 * w)
        frame = pd.DataFrame({"W": w, "A": a, "Y": 0.5 * w + a * (1 + w) + rng.normal(size=600)})
        effect = law_study(frame).identify(ConditionalContrast(MODIFIERS))
        settings = {
            "outcome_learner": LinearRegression(),
            "treatment_learner": LogisticRegression(),
            "outcome_by_arm": True,
            "q_bounds": (-6.0, 10.0),
            "n_folds": 5,
            "random_state": 0,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # ep.measured_schedule(600) is 2: the same size, declared as a constant.
            constant = effect.estimate(
                "ep", sieve=Sieve(Cosine(["W"], 6), size=lambda n: 2), **settings
            )
            measured = effect.estimate(
                "ep", sieve=Sieve(Cosine(["W"], 6), size=ep.measured_schedule), **settings
            )
        np.testing.assert_allclose(
            constant.predict({"W": np.array([0.5, 1.5])}),
            measured.predict({"W": np.array([0.5, 1.5])}),
        )
        assert measured.status == "supported", measured.status_reason
        assert constant.status == "experimental"
        assert "this declared schedule gives other sizes" in constant.status_reason
