"""The collaborative selection: its loss, its penalty, and the paths it builds.

These are exact checks on the machinery.  Where a statistical claim is made -- that
C-TMLE beats TMLE in mean squared error when an instrument is present -- it needs
replications and belongs in a registered study; what is checked here is that the loss is the
loss it claims to be, that the penalty is what rejects an instrument, and that with
nothing to select the estimator collapses onto a plain TMLE bit for bit.
"""

from __future__ import annotations

import functools
import importlib
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, ClassVar

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from cleverly._inference_status import SPARSE_ARM_STATUS, STATUS_RECORDS
from cleverly._summary import vocabulary
from cleverly.datasets import (
    make_binary_outcome,
    make_cde,
    make_instrument,
    make_linear_ate,
    make_missing_outcome,
    make_multi_arm,
)
from cleverly.estimators import CTMLE, TMLE
from cleverly.estimators import ctmle as ctmle_module
from cleverly.estimators._nuisance import Propensity, UnfittedPropensity
from cleverly.estimators.ctmle import (
    CTMLESelection,
    _Selector,
    _weighted_partial_correlation,
)
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, MethodConfigurationError
from cleverly.exposure_ranking import rank_exposures
from cleverly.learners.crossfit import SplitPlan, make_folds, random_partition
from cleverly.sensitivity.omitted_variable import fit_wide_bound_refusal, sensitivity_elements
from tests import discrete_law as law
from tests.conftest import FAST_KWARGS, linear_ctmle, mean_one_weights

#: The selector-path record, read where every raise and report reads it.
WORKING_MECHANISM = STATUS_RECORDS["working_mechanism_plugin"]

#: In sample: q_bounds stays None, and a cross-fitted continuous fit refuses that.
#: Selector-based collaborative fits draw selection and nested folds whether or not
#: cross_fit is set. Outcome-adaptive fits select nothing and draw neither split.
TMLE_KWARGS = {**FAST_KWARGS, "estimands": ("ate",), "cross_fit": False}

#: Three selection folds rather than the default five: the searches below are the
#: dominant cost in this file and the claims resolve identically either way.
CTMLE_KWARGS = {**TMLE_KWARGS, "selection_folds": 3}
tmle_module = importlib.import_module("cleverly.estimators.tmle")


@functools.cache
def _full_candidate_frame(kind: str) -> Any:
    """One compact frame per data shape the full-candidate identity runs on."""
    if kind == "linear":
        return make_linear_ate(n=400, seed=21)[0]
    if kind == "weighted":
        frame = make_linear_ate(n=400, seed=21)[0].copy()
        frame["w"] = np.asarray(mean_one_weights(len(frame)))
        return frame
    if kind == "binary":
        return make_binary_outcome(n=400, seed=4)[0]
    if kind == "multi_arm":
        return make_multi_arm(n=450, seed=2, family="binomial")[0]
    frame = make_missing_outcome(n=450, seed=3)[0].copy()
    frame.loc[frame["Delta"] == 0, "Y"] = np.nan
    return frame


@dataclass(frozen=True)
class FullCandidateCase:
    """One accepted configuration of a ``discrete`` fit with one full candidate.

    Parameters
    ----------
    name : str
        The test id.
    frame : str
        The key of :func:`_full_candidate_frame`.
    candidate : tuple of str
        The one declared candidate. It holds every covariate, in any order.
    settings : dict
        Estimator settings shared by both fits.
    fit : dict
        Keyword arguments of both ``fit`` calls.
    ctmle : dict
        Settings only the collaborative fit takes.
    band : bool
        Whether the configuration builds a simultaneous band.
    """

    name: str
    frame: str
    candidate: tuple[str, ...]
    settings: dict[str, Any]
    fit: dict[str, Any] = field(default_factory=lambda: {"outcome": "Y", "treatment": "A"})
    ctmle: dict[str, Any] = field(default_factory=dict)
    band: bool = False

    def fits(self) -> tuple[Any, Any]:
        """The collaborative fit and the ``TMLE`` fit, on the same frame and settings."""
        frame = _full_candidate_frame(self.frame)
        settings = {**FAST_KWARGS, **self.settings}
        collaborative = CTMLE(
            **settings, **self.ctmle, strategy="discrete", candidates=[self.candidate]
        )
        plain = TMLE(**settings)
        return (
            collaborative.fit(frame, **self.fit).single(),
            plain.fit(frame, **self.fit).single(),
        )


_W4 = ("W1", "W2", "W3", "W4")
_W3 = ("W1", "W2", "W3")
_IN_SAMPLE = {"cross_fit": False}
_CROSS_FIT = {"cross_fit": True, "n_folds": 3, "random_state": 5}

#: The configurations the identity test runs. Together they cover in-sample and
#: cross-fitted fits, two and three arms, fixed weights, a missing outcome, each of
#: ``ey``, ``ate``, ``rr`` and ``or``, a simultaneous band, ``repeats`` and the bootstrap.
FULL_CANDIDATE_CASES: tuple[FullCandidateCase, ...] = (
    FullCandidateCase("in_sample_ate", "linear", _W4, {**_IN_SAMPLE, "estimands": ("ate",)}),
    FullCandidateCase(
        "candidate_order_is_free",
        "linear",
        ("W4", "W2", "W3", "W1"),
        {**_IN_SAMPLE, "estimands": ("ate",)},
    ),
    FullCandidateCase(
        "fixed_weights",
        "weighted",
        _W4,
        {**_IN_SAMPLE, "estimands": ("ate",)},
        fit={"outcome": "Y", "treatment": "A", "weights": "w"},
    ),
    FullCandidateCase(
        "ratio_band",
        "binary",
        _W3,
        {**_IN_SAMPLE, "estimands": ("ate", "rr", "or"), "simultaneous": True, "random_state": 3},
        band=True,
    ),
    FullCandidateCase(
        "cross_fit_band",
        "binary",
        _W3,
        {**_CROSS_FIT, "estimands": ("ate", "ey"), "simultaneous": True},
        band=True,
    ),
    FullCandidateCase(
        "repeats", "binary", _W3, {**_CROSS_FIT, "estimands": ("ate",), "repeats": 3}
    ),
    FullCandidateCase(
        "bootstrap",
        "binary",
        _W3,
        {**_IN_SAMPLE, "estimands": ("rr",), "n_bootstrap": 3, "random_state": 7},
        ctmle={"selection_estimand": "rr"},
    ),
    FullCandidateCase(
        "multi_arm_means",
        "multi_arm",
        _W3,
        {**_IN_SAMPLE, "estimands": ("ey",), "simultaneous": True, "random_state": 3},
        ctmle={"selection_estimand": "ey"},
        band=True,
    ),
    FullCandidateCase(
        "multi_arm_cross_fit",
        "multi_arm",
        _W3,
        {**_CROSS_FIT, "estimands": ("or",), "reference": "low"},
        ctmle={"selection_estimand": "or"},
    ),
    FullCandidateCase(
        "missing_outcome",
        "missing",
        _W3,
        {**_IN_SAMPLE, "estimands": ("ate",)},
        fit={"outcome": "Y", "treatment": "A", "delta": "Delta"},
    ),
)


@pytest.mark.parametrize(
    ("strategy", "extra"),
    [
        ("greedy", {}),
        ("ordered", {"ordering": ["W1", "W2", "W3", "W4"]}),
        ("discrete", {"candidates": [(), ("W1",), ("W1", "W2")]}),
        ("oat", {"selection_folds": 5}),
    ],
)
def test_every_ctmle_strategy_skips_the_unused_shared_propensity_fit(
    monkeypatch: pytest.MonkeyPatch, strategy: str, extra: dict[str, object]
) -> None:
    """And what stands in for the skipped fit cannot be mistaken for a fitted mechanism.

    A zero-filled placeholder would clip to :meth:`Propensity.bounded`'s floor and give a
    finite, plausible, wrong estimate if a strategy ever failed to substitute its own
    ``g``.  This asserts the staging value refuses to be read at all, and then that every
    strategy did in fact replace it.
    """
    seen: list[bool] = []
    staged: list[Propensity] = []
    original = tmle_module.fit_nuisances

    def recording(*args: object, **kwargs: object) -> object:
        seen.append(bool(kwargs["fit_treatment"]))
        estimates = original(*args, **kwargs)
        staged.append(estimates.propensity)
        return estimates

    monkeypatch.setattr(tmle_module, "fit_nuisances", recording)
    frame, _ = make_linear_ate(n=180, seed=91)
    fit = (
        CTMLE(**{**CTMLE_KWARGS, "strategy": strategy, **extra})
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )
    assert seen == [False]

    placeholder = staged[0]
    assert isinstance(placeholder, UnfittedPropensity)
    assert placeholder.values.shape == (len(frame), 2)
    assert np.isnan(placeholder.values).all()
    with pytest.raises(ValueError, match="never fitted"):
        placeholder.arm(1.0)
    with pytest.raises(ValueError, match="never fitted"):
        placeholder.bounded((0.01, 0.99))

    selected = fit.nuisance.propensity
    assert not isinstance(selected, UnfittedPropensity)
    assert np.isfinite(selected.arm(1.0)).all()


class _RecordingRegressor(RegressorMixin, BaseEstimator):
    """Constant learner that records the row identifier in every training call."""

    fits: ClassVar[list[np.ndarray]] = []
    predictions: ClassVar[list[tuple[np.ndarray, np.ndarray]]] = []

    def fit(
        self, design: np.ndarray, target: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> _RecordingRegressor:
        self.fit_rows_ = np.asarray(design[:, 1], dtype=int)
        type(self).fits.append(self.fit_rows_)
        self.mean_ = float(np.average(target, weights=sample_weight))
        return self

    def predict(self, design: np.ndarray) -> np.ndarray:
        type(self).predictions.append((self.fit_rows_, np.asarray(design[:, 1], dtype=int)))
        return np.full(design.shape[0], self.mean_)


class _RecordingClassifier(ClassifierMixin, BaseEstimator):
    """Intercept classifier recording the row IDs it fits and predicts."""

    fits: ClassVar[list[np.ndarray]] = []
    predictions: ClassVar[list[tuple[np.ndarray, np.ndarray]]] = []

    def fit(
        self, design: np.ndarray, target: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> _RecordingClassifier:
        self.fit_rows_ = np.asarray(design[:, 0], dtype=int)
        type(self).fits.append(self.fit_rows_)
        self.rate_ = float(np.average(target, weights=sample_weight))
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, design: np.ndarray) -> np.ndarray:
        type(self).predictions.append((self.fit_rows_, np.asarray(design[:, 0], dtype=int)))
        return np.column_stack(
            [
                np.full(design.shape[0], 1.0 - self.rate_),
                np.full(design.shape[0], self.rate_),
            ]
        )


def _selector(
    frame: object, *, weights: str | None = None, **overrides: object
) -> tuple[_Selector, object]:
    """A selector wired up exactly as ``CTMLE._nuisances`` wires one."""
    estimator = CTMLE(**{**CTMLE_KWARGS, **overrides})
    data = estimator._prepare(
        frame,
        outcome="Y",
        treatment="A",
        covariates=None,
        delta=None,
        weights=weights,
        id=None,
        intermediate=None,
    )
    scaler = estimator._scaler(data)
    folds = estimator._folds(data)
    config = estimator._config(data, ("ate",), scaler, folds)
    base = estimator._fit_nuisances(data, folds, scaler, None)
    return _Selector(estimator, data, base, config.g_bounds, None), base


def _weighted(frame: Any) -> Any:
    """The same frame with a nonconstant observation weight column.

    :func:`mean_one_weights` says why the profile has mean one and why it is nonconstant.
    The weighted fixture therefore differs from the unweighted one in the row mass alone.
    """
    weighted_frame = frame.copy()
    weighted_frame["weight"] = mean_one_weights(len(frame))
    return weighted_frame


def _weighted_correlation(left: Any, right: Any, weights: Any) -> float:
    """Weighted Pearson correlation, written out longhand."""
    left_centered = left - np.average(left, weights=weights)
    right_centered = right - np.average(right, weights=weights)
    covariance = np.average(left_centered * right_centered, weights=weights)
    scale = np.sqrt(
        np.average(left_centered**2, weights=weights)
        * np.average(right_centered**2, weights=weights)
    )
    return float(covariance / scale)


def _closed_form_partial_correlation(
    left: Any, right: Any, conditional: Any, weights: Any
) -> float:
    """``(r_xy - r_xa r_ya) / sqrt((1 - r_xa^2)(1 - r_ya^2))``, for one binary conditional.

    The published closed form, and a second implementation of what
    :func:`_weighted_partial_correlation` computes by residualising both variables on ``A``
    with a weighted least-squares fit. Nothing here calls that function, so an expectation
    built on this cannot move with the code it is checking.
    """
    xy = _weighted_correlation(left, right, weights)
    xa = _weighted_correlation(left, conditional, weights)
    ya = _weighted_correlation(right, conditional, weights)
    return float((xy - xa * ya) / np.sqrt((1.0 - xa**2) * (1.0 - ya**2)))


@pytest.fixture(scope="module")
def instrument_frame() -> object:
    frame, _ = make_instrument(n=700, seed=0)
    return frame


@pytest.fixture(scope="module")
def selector(instrument_frame) -> _Selector:
    # Cross-fitted: _selector builds a fit from the estimator's internals directly and
    # never reaches TMLE._resolve_estimands_for_data, so the q_bounds refusal a public
    # .fit() call would raise on this Gaussian law never fires here.
    return _selector(instrument_frame, cross_fit=True)[0]


@pytest.fixture(scope="module")
def weighted_selector(instrument_frame) -> _Selector:
    return _selector(_weighted(instrument_frame), weights="weight", cross_fit=True)[0]


class TestLoss:
    def test_the_weighted_fixture_carries_a_nonconstant_row_mass(
        self, selector, weighted_selector
    ) -> None:
        # Every formula check below runs against both selectors. This is what stops the
        # weighted run from being a second copy of the unweighted one.
        assert np.allclose(selector.data.weights, 1.0)
        assert not np.allclose(weighted_selector.data.weights, 1.0)
        assert float(np.mean(weighted_selector.data.weights)) == pytest.approx(1.0, rel=1e-12)

    @pytest.mark.parametrize("fixture", ["selector", "weighted_selector"])
    def test_squared_error_matches_the_formula(self, fixture, request) -> None:
        selector = request.getfixturevalue(fixture)
        rows = selector.all_rows
        candidate = selector._candidate(("W1",), selector.base.outcome, rows, None, "t", 1)
        residual = selector.scaled - candidate.targeted.observed
        expected = float(np.sum(selector.data.weights * residual**2))
        assert candidate.loss == pytest.approx(expected, rel=1e-12)

    def test_a_continuous_outcome_uses_squared_error_by_default(self, selector) -> None:
        assert selector.loss_kind == "squared"

    def test_a_binary_outcome_uses_the_log_likelihood_by_default(self) -> None:
        from cleverly.datasets import make_binary_outcome

        frame, _ = make_binary_outcome(n=400, seed=2)
        assert _selector(frame)[0].loss_kind == "loglik"

    @pytest.mark.parametrize("weights", [None, "weight"])
    def test_the_log_likelihood_matches_the_formula(self, instrument_frame, weights) -> None:
        frame = instrument_frame if weights is None else _weighted(instrument_frame)
        selector = _selector(frame, weights=weights, loss="loglik")[0]
        rows = selector.all_rows
        candidate = selector._candidate(("W1",), selector.base.outcome, rows, None, "t", 1)
        q = np.clip(candidate.targeted.observed, 1e-12, 1.0 - 1e-12)
        y = selector.scaled
        expected = float(
            -np.sum(selector.data.weights * (y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))
        )
        assert candidate.loss == pytest.approx(expected, rel=1e-12)

    def test_the_loss_only_counts_rows_with_an_observed_outcome(self, selector) -> None:
        rows = selector.all_rows
        candidate = selector._candidate((), selector.base.outcome, rows, None, "t", 1)
        half = rows[: rows.size // 2]
        assert selector.loss(candidate.targeted, half) < candidate.loss


class TestPenalty:
    def test_it_matches_the_published_formula(self, selector) -> None:
        rows = selector.all_rows
        candidate = selector._candidate(("W1",), selector.base.outcome, rows, None, "t", 1)
        ic = selector.influence(candidate.targeted, candidate.submodel, rows)
        expected = float(np.var(ic, ddof=1) + ic.size * np.mean(ic) ** 2)
        assert selector.penalty(candidate.targeted, candidate.submodel, rows) == pytest.approx(
            expected, rel=1e-12
        )

    def test_the_risk_is_the_loss_plus_the_penalty(self, selector) -> None:
        rows = selector.all_rows
        candidate = selector._candidate(("W3",), selector.base.outcome, rows, None, "t", 1)
        penalty = selector.penalty(candidate.targeted, candidate.submodel, rows)
        assert candidate.risk == pytest.approx(candidate.loss + penalty, rel=1e-12)

    def test_the_penalty_is_what_makes_an_instrument_expensive(self, selector) -> None:
        # W1 confounds; W2 predicts treatment and nothing else. Adjusting for W2 buys
        # no bias reduction and pushes g towards 0 and 1, so 1/g -- and with it the
        # influence curve's variance -- inflates. That inflation is the penalty, and
        # it is the only term that can tell the two covariates apart.
        rows = selector.all_rows
        confounder = selector._candidate(("W1",), selector.base.outcome, rows, None, "a", 1)
        instrument = selector._candidate(("W2",), selector.base.outcome, rows, None, "b", 1)

        penalties = {
            name: selector.penalty(candidate.targeted, candidate.submodel, rows)
            for name, candidate in (("W1", confounder), ("W2", instrument))
        }
        assert penalties["W2"] > 1.2 * penalties["W1"]
        # And the penalty is decisive: it reverses the ranking the bare loss gives.
        assert instrument.loss < confounder.loss
        assert instrument.risk > confounder.risk

    def test_turning_the_penalty_off_leaves_the_bare_loss(self, instrument_frame) -> None:
        selector = _selector(instrument_frame, penalty=False)[0]
        rows = selector.all_rows
        candidate = selector._candidate(("W2",), selector.base.outcome, rows, None, "t", 1)
        assert candidate.risk == candidate.loss

    @pytest.mark.parametrize("fixture", ["selector", "weighted_selector"])
    def test_treatment_risk_is_weighted_binomial_deviance(self, fixture, request) -> None:
        """And the weight factor is what the weighted case rejects when it goes missing.

        The deviance is the one selector quantity the fitted estimate never reads, so a
        dropped ``w *`` here changes a reported diagnostic and nothing else. The
        unweighted-expectation assertion is the control: without it the weighted case
        would pass against an implementation that summed the log likelihood bare.
        """
        selector = request.getfixturevalue(fixture)
        rows = selector.all_rows
        candidate = selector._candidate(("W1",), selector.base.outcome, rows, None, "g-risk", 1)
        propensity = np.clip(candidate.propensity.values[:, 1], 1e-12, 1.0 - 1e-12)
        treatment = selector.data.treatment
        deviance = treatment * np.log(propensity) + (1.0 - treatment) * np.log(1.0 - propensity)
        expected = -np.sum(selector.data.weights * deviance)
        assert candidate.treatment_risk == pytest.approx(float(expected), rel=1e-12)
        if fixture == "weighted_selector":
            assert candidate.treatment_risk != pytest.approx(float(-np.sum(deviance)), rel=1e-6)


class TestPaths:
    def test_the_greedy_path_is_nested(self, selector) -> None:
        path = selector.build_path(train=None, tag="p")
        assert path[0].covariates == ()
        for previous, candidate in pairwise(path):
            assert candidate.covariates[:-1] == previous.covariates
            assert candidate.covariates[-1] not in previous.covariates
        assert set(path[-1].covariates) == set(selector.data.covariate_names)

    def test_the_greedy_search_adds_the_instrument_last(self, selector) -> None:
        # The forward search is deterministic given the data, so this is an exact
        # assertion about one sample rather than a coverage claim. W2 predicts
        # treatment better than anything else available, so a search scored on
        # treatment prediction would take it *first*; scored collaboratively against
        # the targeted outcome model it is the covariate of last resort.
        path = selector.build_path(train=None, tag="p2")
        assert path[-1].covariates[-1] == "W2"

    def test_the_risk_only_rises_after_a_tmle_step_increment(self, selector) -> None:
        # The forward search accepts a worse candidate in exactly one situation: it
        # has already incremented the TMLE step and must move on regardless. Any
        # other increase would mean the monotonicity argument had broken.
        path = selector.build_path(train=None, tag="q")
        for previous, candidate in pairwise(path):
            if candidate.risk > previous.risk:
                assert candidate.n_steps > previous.n_steps

    def test_the_default_ordering_is_the_published_logistic_preorder(
        self, instrument_frame
    ) -> None:
        # The published logistic preorder ranks one-variable propensity candidates by
        # the empirical loss of the Qbar they target, rather than by marginal Y
        # correlation.  Recompute that definition independently for every variable.
        ordered = _selector(instrument_frame, strategy="ordered")[0]
        losses = {}
        for name in ordered.data.covariate_names:
            propensity = ordered.propensity((name,), None, "longhand")
            submodel = ordered.submodel(propensity)
            targeted, _ = ordered.target(ordered.base.outcome, submodel, ordered.all_rows)
            losses[name] = ordered.loss(targeted, ordered.all_rows)
        expected = tuple(sorted(losses, key=losses.__getitem__))
        assert ordered._ordering(ordered.all_rows, None) == expected

    def test_logistic_preorder_places_the_smaller_loss_first(
        self, instrument_frame, monkeypatch
    ) -> None:
        selector = _selector(instrument_frame, strategy="ordered")[0]
        scores = {"W1": 0.8, "W2": 0.2, "W3": 0.5}
        monkeypatch.setattr(
            selector,
            "_fit_propensity_with",
            lambda learner, names, train: np.full(selector.data.n, scores[names[0]]),
        )
        monkeypatch.setattr(selector, "submodel", lambda propensity: propensity)
        monkeypatch.setattr(
            selector,
            "target",
            lambda initial, submodel, rows: (submodel, np.zeros(1)),
        )
        monkeypatch.setattr(selector, "loss", lambda targeted, rows: float(targeted[0]))
        assert selector._ordering(selector.all_rows, None) == ("W2", "W3", "W1")

    @pytest.mark.parametrize("weights", [None, "weight"])
    def test_partial_correlation_ordering_matches_weighted_residualization(
        self, instrument_frame, weights
    ) -> None:
        """And the expectation is built without calling the function the order comes from.

        The score is ``_weighted_partial_correlation``, so an expectation that calls it
        moves with any defect in it and the two sides agree for the wrong reason.
        :func:`_closed_form_partial_correlation` is the published formula instead, and it
        residualises nothing.

        The unweighted control is the other half. On the weighted fixture the two masses
        rank the covariates differently, ``('W2', 'W1', 'W3')`` weighted against
        ``('W2', 'W3', 'W1')`` unweighted, so an ordering that read no mass would fail here.
        """
        frame = instrument_frame if weights is None else _weighted(instrument_frame)
        selector = _selector(
            frame, weights=weights, strategy="ordered", preorder="partial_correlation"
        )[0]
        rows = selector.all_rows
        usable = rows[selector.data.observed[rows]]
        residual = selector.scaled[usable] - selector.base.outcome.observed[usable]
        treated = (selector.data.treatment[usable] == selector.data.arm_codes[1]).astype(float)

        def ranked(mass):
            scores = {
                name: abs(
                    _closed_form_partial_correlation(
                        residual, selector.data.covariates[usable, column], treated, mass
                    )
                )
                for column, name in enumerate(selector.data.covariate_names)
            }
            return tuple(sorted(scores, key=scores.__getitem__, reverse=True))

        mass = selector.data.weights[usable]
        assert selector._ordering(rows, None) == ranked(mass)
        if weights is not None:
            assert not np.allclose(mass, 1.0)
            assert ranked(np.ones_like(mass)) != ranked(mass)

    def test_partial_correlation_preorder_places_the_larger_magnitude_first(
        self, instrument_frame, monkeypatch
    ) -> None:
        selector = _selector(instrument_frame, strategy="ordered", preorder="partial_correlation")[
            0
        ]
        scores = iter((0.2, -0.9, 0.5))
        monkeypatch.setattr(
            ctmle_module,
            "_weighted_partial_correlation",
            lambda left, right, conditional, weights: next(scores),
        )
        assert selector._ordering(selector.all_rows, None) == ("W2", "W3", "W1")

    def test_weighted_partial_correlation_matches_the_closed_form(self) -> None:
        left = np.array([0.0, 1.0, 4.0, 2.0, 5.0, 8.0])
        right = np.array([1.0, 3.0, 2.0, 6.0, 7.0, 4.0])
        conditional = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
        weights = np.array([1.0, 2.0, 1.0, 4.0, 2.0, 3.0])

        expected = _closed_form_partial_correlation(left, right, conditional, weights)
        assert _weighted_partial_correlation(left, right, conditional, weights) == pytest.approx(
            expected, rel=1e-12
        )

    def test_an_explicit_ordering_is_followed_exactly(self, instrument_frame) -> None:
        selector = _selector(instrument_frame, strategy="ordered", ordering=["W3", "W2", "W1"])[0]
        path = selector.build_path(train=None, tag="o")
        assert [candidate.covariates for candidate in path] == [
            (),
            ("W3",),
            ("W3", "W2"),
            ("W3", "W2", "W1"),
        ]

    def test_a_discrete_path_is_the_candidate_list(self, instrument_frame) -> None:
        candidates = [("W1",), ("W1", "W3"), ("W2",)]
        selector = _selector(instrument_frame, strategy="discrete", candidates=candidates)[0]
        path = selector.build_path(train=None, tag="d")
        assert [candidate.covariates for candidate in path] == candidates
        # Each fluctuates from the same initial fit, so none of them chains onto another.
        assert {candidate.n_steps for candidate in path} == {1}

    @pytest.mark.parametrize("fixture", ["selector", "weighted_selector"])
    def test_the_intercept_candidate_is_the_marginal_treatment_rate(self, fixture, request) -> None:
        """Every path's first candidate is the arm's *weighted* share of the fitting rows.

        :meth:`_Selector._intercept_propensity` computes ``sum(w 1{A = a}) / sum(w)`` per
        fold rather than a row count, so the expectation is rebuilt fold by fold at the same
        mass. A marginal-rate comparison alone cannot see the weight factor: this profile is
        independent of treatment, so the weighted and unweighted marginal rates are 0.4918
        and 0.4929, closer together than the cross-fitting jitter that comparison allows for.
        The per-fold reconstruction separates them, and the unweighted control below is what
        states that it does.
        """
        selector = request.getfixturevalue(fixture)
        data = selector.data
        # Cross-fitted, so each row gets the rate computed without it.
        values = selector.propensity((), None, "i")
        assert values.values.min() > 0.0 and values.values.max() < 1.0
        np.testing.assert_allclose(values.values.sum(axis=1), 1.0)
        assert float(np.mean(values.values[:, 1])) == pytest.approx(
            float(np.average(data.treatment, weights=data.weights)), abs=0.02
        )

        def rebuilt(mass):
            expected = np.empty_like(values.values)
            for fit_rows, test in selector.base.folds:
                total = float(np.sum(mass[fit_rows]))
                expected[test] = [
                    np.sum(mass[fit_rows] * (data.treatment[fit_rows] == arm)) / total
                    for arm in data.arm_codes
                ]
            return expected

        np.testing.assert_allclose(values.values, rebuilt(data.weights), rtol=1e-12)
        if fixture == "weighted_selector":
            assert not np.allclose(data.weights, 1.0)
            assert not np.allclose(values.values, rebuilt(np.ones_like(data.weights)), atol=1e-6)


class TestSelection:
    def test_selection_folds_cross_fit_qbar_without_validation_rows(self) -> None:
        frame, _ = make_instrument(n=90, seed=13)
        frame.insert(2, "row_id", np.arange(len(frame)))
        selector = _selector(
            frame,
            strategy="discrete",
            candidates=[()],
            outcome_learner=_RecordingRegressor(),
            cross_fit=False,
            n_folds=5,
            selection_folds=3,
        )[0]
        path = selector.build_path(train=None, tag="full")
        _RecordingRegressor.fits.clear()
        _RecordingRegressor.predictions.clear()
        selector.cross_validate(len(path))

        assert len(_RecordingRegressor.fits) == 3 * (2 + 1)
        assert _RecordingRegressor.predictions
        for fitted, predicted in _RecordingRegressor.predictions:
            assert set(fitted).isdisjoint(predicted)
        outer = make_folds(
            selector.data.n,
            3,
            stratify=selector.est._fold_strata(selector.data),
            cluster=selector.data.cluster,
            random_state=selector.seed,
        )
        fits_per_outer = selector.est.selection_inner_folds + 1
        for fold, (train, _) in enumerate(outer):
            start = fold * fits_per_outer
            fitted_sets = [
                set(values) for values in _RecordingRegressor.fits[start : start + fits_per_outer]
            ]
            expected_full_fit = set(selector.data.covariates[train, 0].astype(int))
            assert expected_full_fit in fitted_sets

    def test_selection_folds_cross_fit_candidate_propensities(self) -> None:
        frame, _ = make_instrument(n=90, seed=14)
        frame.insert(2, "row_id", np.arange(len(frame)))
        selector = _selector(
            frame,
            strategy="discrete",
            candidates=[("row_id",)],
            treatment_learner=_RecordingClassifier(),
            cross_fit=False,
            n_folds=5,
            selection_folds=2,
        )[0]
        path = selector.build_path(train=None, tag="full")
        _RecordingClassifier.fits.clear()
        _RecordingClassifier.predictions.clear()
        selector.cross_validate(len(path))

        assert _RecordingClassifier.predictions
        for fitted, predicted in _RecordingClassifier.predictions:
            assert set(fitted).isdisjoint(predicted)
        outer = make_folds(
            selector.data.n,
            2,
            stratify=selector.est._fold_strata(selector.data),
            cluster=selector.data.cluster,
            random_state=selector.seed,
        )
        fits_per_outer = selector.est.selection_inner_folds + 1
        assert len(_RecordingClassifier.fits) == len(outer) * fits_per_outer
        for fold, (_, validation) in enumerate(outer):
            start = fold * fits_per_outer
            for fitted in _RecordingClassifier.fits[start : start + fits_per_outer]:
                assert set(fitted).isdisjoint(validation)

    def test_selection_folds_keep_the_outer_outcome_scaler(self) -> None:
        frame, _ = make_instrument(n=90, seed=15)
        selector = _selector(frame, selection_folds=2)[0]
        folds = make_folds(
            selector.data.n,
            2,
            stratify=selector.est._fold_strata(selector.data),
            cluster=selector.data.cluster,
            random_state=selector.seed,
        )
        train, _ = next(iter(folds))
        nested, mask = selector._nested_folds(train)
        fold_base = selector._selection_base(nested, mask)
        assert fold_base.scaler is selector.base.scaler

    def test_it_picks_the_minimum_cross_validated_risk(self, instrument_frame) -> None:
        estimator = CTMLE(
            **{**CTMLE_KWARGS, "strategy": "discrete", "candidates": [("W1",), ("W2",), ("W3",)]}
        )
        result = estimator.fit(instrument_frame, outcome="Y", treatment="A").single()
        selection = result.extra["ctmle"]
        assert selection.selected == int(np.argmin(selection.cv_risk))
        assert selection.selected_covariates == selection.path[selection.selected]

    def test_the_scalable_search_leaves_the_instrument_out(self) -> None:
        """The instrument is never selected -- but read the next test before believing this.

        The assertion is true and reproducible: over ten seeds the ordered search puts
        ``W2`` in the selected model zero times.  What it does *not* establish is that the
        search discriminated against the instrument, because on this process the selected
        model is usually **empty**, and the empty set excludes ``W2`` for free.
        :meth:`test_the_exclusion_is_mostly_carried_by_selecting_nothing` measures that
        directly rather than leaving it implicit.
        """
        excluded = 0
        for seed in range(5):
            frame, _ = make_instrument(n=700, seed=seed)
            selection = (
                CTMLE(**{**CTMLE_KWARGS, "strategy": "ordered"})
                .fit(frame, outcome="Y", treatment="A")
                .single()
                .extra["ctmle"]
            )
            excluded += "W2" not in selection.selected_covariates
        assert excluded == 5

    def test_the_right_outcome_model_makes_the_empty_propensity_optimal(self) -> None:
        """The selected propensity is empty on every fixed seed for this process.

        This is recorded as an assertion rather than left as folklore, because it changes
        what every other C-TMLE claim in the suite is evidence *for*.  On
        :func:`~cleverly.datasets.instrument_dgp` a GLM is correctly specified for
        ``Qbar`` -- the outcome mean is exactly ``1 + a + 1.5 W1 + 0.8 W3`` -- so under
        collaborative double robustness the confounding is already handled before ``g`` is
        asked for anything, and an empty propensity model is a legitimate risk-minimising
        choice rather than a failure. Measured at ``n = 700`` after nested selection
        cross-fitting, the ordered search selects nothing in all five fixed seeds below.

        The consequence is the point, and it was checked rather than assumed: replacing the
        selection with ``selected = 0`` -- a selector hard-wired to return the empty
        candidate -- left every C-TMLE test in this suite passing except this one and the
        four in
        :class:`tests.e2e.test_ctmle.TestSelectionIsForcedWhenTheOutcomeModelCannotHelp`.
        The loss, penalty and path tests below all passed too, because they exercise
        :class:`~cleverly.estimators.ctmle._Selector`'s methods directly and never reach the
        step that chooses among candidates.

        So the variance and RMSE comparisons in the registered study are not evidence that the
        collaborative search works; they are evidence that a propensity model containing an
        instrument costs variance, which is a fact about plain TMLE.  The test that does
        discriminate has to make selecting nothing *wrong*, which means taking away the
        correctly specified outcome model -- see the class named above.
        """
        empty = 0
        for seed in range(5):
            frame, _ = make_instrument(n=700, seed=seed)
            selection = (
                CTMLE(**{**CTMLE_KWARGS, "strategy": "ordered"})
                .fit(frame, outcome="Y", treatment="A")
                .single()
                .extra["ctmle"]
            )
            empty += len(selection.selected_covariates) == 0
        # This is no longer used as a loose proxy for search discrimination. The direct
        # forced-misspecification suite below is what fails a do-nothing selector.
        assert empty == 5, f"empty in {empty} of 5 seeds"

    def test_the_empty_model_beats_the_full_one_when_the_outcome_model_is_right(self) -> None:
        # The head-to-head behind the test above, without the search's noise: offered only
        # "adjust for nothing" and "adjust for everything", the risk criterion prefers
        # nothing on this process. That is the correct answer here -- and it is why the
        # dominance comparisons cannot tell a working search from a broken one.
        frame, _ = make_instrument(n=700, seed=0)
        selection = (
            CTMLE(
                **{
                    **CTMLE_KWARGS,
                    "strategy": "discrete",
                    "candidates": [(), ("W1", "W2", "W3")],
                }
            )
            .fit(frame, outcome="Y", treatment="A")
            .single()
            .extra["ctmle"]
        )
        assert selection.selected_covariates == ()
        assert selection.cv_risk[0] < selection.cv_risk[1]

    def test_the_selected_model_is_the_one_that_was_used(self, instrument_frame) -> None:
        result = CTMLE(**CTMLE_KWARGS).fit(instrument_frame, outcome="Y", treatment="A").single()
        selection = result.extra["ctmle"]
        assert result.nuisance.treatment_covariates == selection.selected_covariates
        assert set(selection.dropped) == set(selection.covariates) - set(
            selection.selected_covariates
        )

    def test_selection_is_recorded_for_every_search(self, instrument_frame) -> None:
        for strategy, extra in (
            ("greedy", {}),
            ("ordered", {}),
            ("discrete", {"candidates": [("W1",), ("W1", "W2")]}),
        ):
            result = (
                CTMLE(**{**CTMLE_KWARGS, "strategy": strategy, **extra})
                .fit(instrument_frame, outcome="Y", treatment="A")
                .single()
            )
            selection = result.extra["ctmle"]
            assert selection.strategy == strategy
            assert len(selection.cv_risk) == len(selection.path)
            assert len(selection.train_risk) == len(selection.path)
            assert np.isfinite(selection.cv_risk).all()


class TestOutcomeAdaptiveCrossFitting:
    @pytest.mark.parametrize("design", ["per_arm", "shared"])
    def test_validation_outcomes_cannot_reach_their_own_propensity(self, design: str) -> None:
        """The adaptive propensity and its generated design are one fold-local learner.

        Both designs: the per-arm design fits one binary mechanism per arm inside each
        fold, on that fold's own outcome model, and the shared design one categorical one.

        Fold zero's outcomes are changed while its treatment, covariates, and declared
        split stay fixed.  Its outcome model is trained outside fold zero, and its
        propensity model must use that same model's predictions on the training rows.
        Therefore neither nuisance prediction evaluated in fold zero may move.  The
        other folds are required to move so the mutation is a live leakage detector.
        """
        from cleverly.datasets import make_binary_outcome

        frame, _ = make_binary_outcome(n=180, seed=31)
        drawn = random_partition(len(frame), 3, seed=31)
        assignment = drawn.assignment
        plan = SplitPlan.from_folds([drawn])
        settings = {
            **TMLE_KWARGS,
            # Cross-fitted: this is the leakage witness itself, on a binary law so the
            # q_bounds refusal TMLE_KWARGS otherwise avoids does not apply here anyway.
            "cross_fit": True,
            "strategy": "oat",
            "oat_design": design,
            "n_folds": 3,
            "split_plan": plan,
            "outcome_learner": LogisticRegression(C=1e6, max_iter=1000),
            "treatment_learner": LogisticRegression(C=1e6, max_iter=1000),
        }
        original = CTMLE(**settings).fit(frame, outcome="Y", treatment="A").single()
        changed = frame.copy()
        validation = assignment == 0
        changed.loc[validation, "Y"] = 1 - changed.loc[validation, "Y"]
        mutated = CTMLE(**settings).fit(changed, outcome="Y", treatment="A").single()

        np.testing.assert_allclose(
            original.nuisance.outcome.observed[validation],
            mutated.nuisance.outcome.observed[validation],
            rtol=0.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            original.nuisance.propensity.values[validation],
            mutated.nuisance.propensity.values[validation],
            rtol=0.0,
            atol=1e-12,
        )
        assert not np.allclose(
            original.nuisance.propensity.values[~validation],
            mutated.nuisance.propensity.values[~validation],
            rtol=0.0,
            atol=1e-8,
        )


# CTMLE reads its curve at the mechanism it selects, never at a calibrated one, so the plain fit
# it must equal reads the fitted mechanism too.
@pytest.mark.usefixtures("without_propensity_calibration")
class TestEquivalenceWithPlainTmle:
    @pytest.mark.parametrize("case", FULL_CANDIDATE_CASES, ids=lambda case: case.name)
    def test_a_single_full_candidate_reproduces_tmle_exactly(self, case: FullCandidateCase) -> None:
        """With one full candidate there is nothing to select, so C-TMLE is a plain TMLE.

        The fit takes the ordinary status, so its interval, p-value, standard error,
        simultaneous band and bootstrap draws all equal those of the ``TMLE`` fit. Each
        case is one configuration ``CTMLE`` accepts: the probe that chose them found every
        accepted configuration identical to 1e-14, and the declared full candidate is
        admitted on each. ``docs/technical-reference/collaborative-tmle.md`` states the
        contract.
        """
        collaborative, plain = case.fits()
        # A sparse arm labels both fits alike (X151-F5); either status supplies inference.
        assert collaborative.inference_status == plain.inference_status
        assert plain.inference_status in {"influence_curve", SPARSE_ARM_STATUS}
        assert collaborative.extra["ctmle"].path == (tuple(case.candidate),)
        assert set(collaborative.estimates) == set(plain.estimates)
        for name, estimate in plain.estimates.items():
            mine = collaborative[name]
            assert mine.psi == pytest.approx(estimate.psi, abs=1e-12)
            assert mine.std_error == pytest.approx(estimate.std_error, abs=1e-12)
            assert mine.plugin_std_error == pytest.approx(estimate.std_error, abs=1e-12)
            assert mine.pvalue == pytest.approx(estimate.pvalue, abs=1e-12)
            np.testing.assert_allclose(mine.ci, estimate.ci, atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(
                mine.influence_curve, estimate.influence_curve, atol=1e-12, rtol=0.0
            )
        assert (collaborative.simultaneous is None) == (plain.simultaneous is None)
        assert (plain.simultaneous is not None) == case.band
        if plain.simultaneous is not None:
            assert collaborative.simultaneous is not None
            for name, band in plain.simultaneous.bands.items():
                np.testing.assert_allclose(
                    collaborative.simultaneous.bands[name], band, atol=1e-12, rtol=0.0
                )
        assert (collaborative.bootstrap is None) == (plain.bootstrap is None)
        if plain.bootstrap is not None:
            assert collaborative.bootstrap is not None
            for name, draws in plain.bootstrap.draws.items():
                np.testing.assert_allclose(
                    collaborative.bootstrap.draws[name], draws, atol=1e-12, rtol=0.0
                )

    def test_the_selected_targeted_outcome_is_the_final_targeting_start(
        self, instrument_frame
    ) -> None:
        result = CTMLE(**CTMLE_KWARGS).fit(instrument_frame, outcome="Y", treatment="A").single()
        selected = result.nuisance.targeting_outcome
        assert selected is not None
        final = result.fluctuations["mean"]
        assert np.max(np.abs(final.epsilon)) < 1e-8
        assert np.allclose(final.targeted.observed, selected.observed, atol=1e-8, rtol=0.0)

    def test_selected_targeting_state_survives_serialization(self, instrument_frame) -> None:
        result = CTMLE(**CTMLE_KWARGS).fit(instrument_frame, outcome="Y", treatment="A").single()
        restored = loads(dumps(result))
        assert result.nuisance.targeting_outcome is not None
        assert restored.nuisance.targeting_outcome is not None
        assert np.array_equal(
            restored.nuisance.targeting_outcome.observed,
            result.nuisance.targeting_outcome.observed,
        )
        assert restored.diagnostics.score_equations().passed

    def test_it_solves_the_score_equation(self, instrument_frame) -> None:
        result = CTMLE(**CTMLE_KWARGS).fit(instrument_frame, outcome="Y", treatment="A").single()
        assert result.diagnostics.score_equations().passed


class TestOnlyTheDeclaredFullCandidateIsAdmitted:
    """The controls that keep the full-candidate admission to the fit that selects nothing.

    ``TestTheWorkingMechanismDiagnosticMissesTheExactVariance`` is the nonzero witness
    that a single candidate short of the full set must keep refusing: its intercept-only
    diagnostic is 0.6345 of the exact variance. The controls here cover the other ways
    a fit can resemble the admitted one.
    """

    @staticmethod
    def _fit(candidates: Any, **overrides: Any) -> Any:
        frame, _ = make_linear_ate(n=300, seed=21)
        return (
            CTMLE(**{**CTMLE_KWARGS, **overrides, "strategy": "discrete", "candidates": candidates})
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )

    @staticmethod
    def _refuses(result: Any) -> None:
        assert result.inference_status == "working_mechanism_plugin"
        with pytest.raises(CapabilityError) as raised:
            _ = result["ate"].ci
        assert WORKING_MECHANISM.reason in str(raised.value)

    @pytest.fixture(scope="class")
    def stops_at_full(self) -> Any:
        """Two candidates, and the search stops at the full set.

        A constant outcome regression leaves all confounding to the mechanism, so the
        cross-validated risk prefers the full set over ``W1`` alone on this sample.
        """
        return self._fit([("W1",), _W4], outcome_learner=DummyRegressor())

    def test_a_single_partial_candidate_refuses(self) -> None:
        self._refuses(self._fit([("W1", "W2", "W3")]))

    def test_a_path_that_stops_at_the_full_set_refuses(self, stops_at_full: Any) -> None:
        # The control is not vacuous: the search did select the full set.
        assert stops_at_full.extra["ctmle"].selected_covariates == _W4
        self._refuses(stops_at_full)

    def test_a_repeated_full_candidate_is_refused(self) -> None:
        # A repeated set is refused before any fit (X153-F4), so it can never read as the
        # one declared full candidate that is admitted.
        with pytest.raises(MethodConfigurationError, match="are the same covariate set"):
            self._fit([_W4, _W4])

    def test_a_repeated_name_is_not_the_full_set(self) -> None:
        key = ctmle_module.declares_no_selection
        assert not key("discrete", [("W1", "W1", "W2", "W3")], None, _W4)
        assert not key("discrete", [(*_W4, "W4")], None, _W4)
        assert key("discrete", [("W4", "W3", "W2", "W1")], None, _W4)

    @pytest.mark.parametrize("strategy", ["greedy", "ordered", "lasso", "oat"])
    def test_other_strategies_are_never_admitted(self, strategy: str) -> None:
        assert not ctmle_module.declares_no_selection(strategy, [_W4], [], _W4)

    def test_only_an_empty_learners_list_is_admitted(self) -> None:
        key = ctmle_module.declares_no_selection
        assert key("learners", None, [], _W4)
        assert not key("learners", None, [object()], _W4)
        assert not key("learners", None, None, _W4)

    @pytest.mark.usefixtures("without_sparse_arm_label")
    def test_the_status_reads_no_fitted_state(self) -> None:
        """The status an unfitted estimator gives is the status the fit stamps."""
        frame, _ = make_linear_ate(n=300, seed=21)
        for candidates in ([_W4], [("W1",), _W4]):
            estimator = CTMLE(**{**CTMLE_KWARGS, "strategy": "discrete", "candidates": candidates})
            before = estimator._inference_status(_prepared(estimator, frame))
            fitted = estimator.fit(frame, outcome="Y", treatment="A").single()
            assert before == fitted.inference_status

    @pytest.mark.usefixtures("without_sparse_arm_label")
    def test_a_key_on_the_fitted_path_would_admit_the_stopping_control(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation control of the status-source test above.

        A key that reads the selected candidate admits the two-candidate fit whose path
        stopped at the full set. That is the fit
        :meth:`test_a_path_that_stops_at_the_full_set_refuses` refuses, so that control
        fails under this mutation.
        """
        original = CTMLE._nuisances

        def recording(self: CTMLE, *args: Any, **kwargs: Any) -> Any:
            nuisance, extra = original(self, *args, **kwargs)
            self._selected_for_mutation = extra["ctmle"].selected_covariates  # type: ignore[attr-defined]
            return nuisance, extra

        def path_keyed(self: CTMLE, data: Any) -> Any:
            selected = getattr(self, "_selected_for_mutation", None)
            if selected is not None and sorted(selected) == sorted(data.covariate_names):
                return "influence_curve"
            return "working_mechanism_plugin"

        monkeypatch.setattr(CTMLE, "_nuisances", recording)
        monkeypatch.setattr(CTMLE, "_inference_status", path_keyed)
        mutated = self._fit([("W1",), _W4], outcome_learner=DummyRegressor())
        assert mutated.extra["ctmle"].selected_covariates == _W4
        assert mutated.inference_status == "influence_curve"
        assert np.isfinite(mutated["ate"].ci).all()


def _prepared(estimator: CTMLE, frame: Any) -> Any:
    """The prepared data of a default ``fit(frame, outcome="Y", treatment="A")``."""
    return estimator._prepare(
        frame,
        outcome="Y",
        treatment="A",
        covariates=None,
        delta=None,
        weights=None,
        weights_type="probability",
        weights_estimated=False,
        id=None,
        intermediate=None,
    )


class TestTheFullCandidateRefit:
    """A refit of the admitted fit stays the ordinary TMLE refit, and keeps its status."""

    @pytest.fixture(scope="class")
    def pair(self, class_without_sparse_arm_label: None) -> tuple[Any, Any]:
        frame, _ = make_linear_ate(n=300, seed=21)
        settings = {**TMLE_KWARGS, "random_state": 11}
        collaborative = (
            CTMLE(**settings, selection_folds=3, strategy="discrete", candidates=[_W4])
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )
        plain = TMLE(**settings).fit(frame, outcome="Y", treatment="A").single()
        return collaborative, plain

    # CTMLE does not calibrate, so the plain refit it must equal does not either.
    @pytest.mark.usefixtures("without_propensity_calibration")
    def test_an_added_covariate_joins_the_one_candidate(self, pair: tuple[Any, Any]) -> None:
        collaborative, plain = pair
        noise = np.random.default_rng(0).normal(size=collaborative.data.n)
        data = collaborative.data.with_extra_covariate(noise, "_noise_0")
        refit = collaborative.estimator.refit(data, intermediate_value=None, random_state=11)
        reference = plain.estimator.refit(data, intermediate_value=None, random_state=11)
        assert refit.extra["ctmle"].path == ((*_W4, "_noise_0"),)
        assert refit.inference_status == "influence_curve"
        assert refit["ate"].psi == pytest.approx(reference["ate"].psi, abs=1e-12)
        assert refit["ate"].std_error == pytest.approx(reference["ate"].std_error, abs=1e-12)
        # The refit works on a copy, so the estimator the result holds keeps its list.
        assert collaborative.estimator.candidates == [_W4]

    def test_random_common_cause_matches_the_tmle_refutation(self, pair: tuple[Any, Any]) -> None:
        collaborative, plain = pair
        options = {"tests": ("random_common_cause",), "n_replicates": 2, "random_state": 5}
        mine = collaborative.diagnostics.refute(**options).tests[0]
        reference = plain.diagnostics.refute(**options).tests[0]
        np.testing.assert_allclose(mine.values, reference.values, atol=1e-12, rtol=0.0)

    def test_a_refit_without_an_added_covariate_keeps_each_candidate(self) -> None:
        """A covariate the fit had, and no candidate names, is not taken as added."""
        frame, _ = make_linear_ate(n=300, seed=21)
        estimator = CTMLE(**{**CTMLE_KWARGS, "strategy": "discrete", "candidates": [("W1",)]})
        data = _prepared(estimator, frame)
        assert estimator._configured_for_refit(data) is estimator
        assert estimator._configured_for_refit(data.subset(np.arange(200))) is estimator
        extended = estimator._configured_for_refit(
            data.with_extra_covariate(np.zeros(data.n), "_noise_0")
        )
        assert extended.candidates == [("W1", "_noise_0")]
        # Each candidate gains an added covariate unless it already names it.
        twice = data.with_extra_covariate(np.zeros(data.n), "_noise_0")
        twice = twice.with_extra_covariate(np.ones(twice.n), "_noise_1")
        several = CTMLE(
            **{**CTMLE_KWARGS, "strategy": "discrete", "candidates": [(), ("W1", "_noise_0")]}
        )
        assert several._configured_for_refit(twice).candidates == [
            ("_noise_0", "_noise_1"),
            ("W1", "_noise_0", "_noise_1"),
        ]

    def test_a_subset_refit_keeps_the_admitted_status(self, pair: tuple[Any, Any]) -> None:
        collaborative, _ = pair
        refit = collaborative.estimator.refit(
            collaborative.data.subset(np.arange(220)), intermediate_value=None
        )
        assert refit.inference_status == "influence_curve"


class TestTheAdmittedFitOnOtherSurfaces:
    """The surfaces that read the fitted method, or the status, on the admitted fit."""

    @pytest.fixture(scope="class")
    def admitted(self, class_without_sparse_arm_label: None) -> Any:
        # n=300: the sparse-arm label (X151-F5) would mask the admitted status these read.
        frame, _ = make_linear_ate(n=300, seed=21)
        return (
            CTMLE(**{**CTMLE_KWARGS, "strategy": "discrete", "candidates": [_W4]})
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )

    def test_the_omitted_variable_bound_still_refuses_and_says_why(self, admitted: Any) -> None:
        """The bound keys on the method, and its sentence fits a fit that selected nothing."""
        refusal = fit_wide_bound_refusal(admitted)
        assert refusal is not None
        reason = refusal.message()
        assert "selected" not in reason
        assert "selects nothing" in reason
        with pytest.raises(CapabilityError) as raised:
            sensitivity_elements(admitted, "ate")
        assert str(raised.value) == reason

    def test_a_selecting_fit_keeps_the_selected_mechanism_sentence(self) -> None:
        """The control: the new sentence is not given to a fit that does select."""
        frame, _ = make_linear_ate(n=300, seed=21)
        selecting = (
            CTMLE(**{**CTMLE_KWARGS, "strategy": "discrete", "candidates": [("W1",), _W4]})
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )
        refusal = fit_wide_bound_refusal(selecting)
        assert refusal is not None
        assert "selected adjustment set" in refusal.message()

    def test_the_logistic_plugin_stays_a_diagnostic(self, admitted: Any) -> None:
        """R ``ctmle``'s logistic term is reported, and the admitted status does not move."""
        diagnostic = ctmle_module.logistic_plugin(admitted)["ate"]
        assert np.isfinite(diagnostic.plugin_logistic_std_error)
        assert admitted.inference_status == "influence_curve"
        assert admitted["ate"].std_error == admitted["ate"].plugin_std_error

    def test_rank_exposures_runs_when_the_candidate_is_each_adjustment_set(self) -> None:
        """One exposure whose adjustment set is the declared candidate is admitted."""
        frame, _ = make_linear_ate(n=300, seed=21)
        estimator = CTMLE(**{**CTMLE_KWARGS, "strategy": "discrete", "candidates": [_W4]})
        ranking = rank_exposures(
            frame, outcome="Y", candidates=["A"], covariates=list(_W4), estimator=estimator
        )
        (entry,) = ranking.entries
        assert np.isfinite(entry.estimate.pvalue)

    def test_rank_exposures_refuses_an_exposure_whose_set_differs(self) -> None:
        """Each exposure's adjustment set differs, so one of them meets the selector status."""
        frame, _ = make_linear_ate(n=300, seed=21)
        frame = frame.assign(B=(frame["W4"] > 0).astype(float))
        estimator = CTMLE(**{**CTMLE_KWARGS, "strategy": "discrete", "candidates": [_W4]})
        with pytest.raises(CapabilityError) as raised:
            rank_exposures(
                frame,
                outcome="Y",
                candidates=["A", "B"],
                covariates=list(_W4),
                estimator=estimator,
            )
        assert WORKING_MECHANISM.reason in str(raised.value)


class TestReporting:
    @pytest.fixture(scope="class")
    def selection(self, instrument_frame) -> object:
        return (
            CTMLE(**CTMLE_KWARGS)
            .fit(instrument_frame, outcome="Y", treatment="A")
            .single()
            .extra["ctmle"]
        )

    def test_the_summary_marks_the_chosen_candidate(self, selection) -> None:
        summary = selection.summary()
        assert summary.heading == vocabulary.SEARCH_TITLE
        assert summary.facts[vocabulary.SEARCH] == vocabulary.CTMLE_SEARCHES["greedy"]
        assert "squared error" in summary.facts[vocabulary.CRITERION]
        marks = [cell.text for cell in summary.table("other").column(vocabulary.CHOSEN.lower())]
        assert marks.count(vocabulary.CHOSEN_MARK) == 1
        assert marks.index(vocabulary.CHOSEN_MARK) == selection.selected

    def test_to_frame_has_one_row_per_candidate(self, selection, instrument_frame) -> None:
        frame = selection.to_frame()
        assert len(frame["candidate"]) == len(selection.path)
        assert sum(frame["selected"]) == 1

    def test_reported_training_components_match_their_formulas(self, selection) -> None:
        np.testing.assert_allclose(
            selection.train_loss + selection.penalty,
            selection.train_risk,
            rtol=1e-12,
            atol=0.0,
        )
        assert np.isfinite(selection.treatment_risk).all()
        assert (selection.treatment_risk > 0.0).all()

    def test_the_intercept_candidate_is_labelled(self, selection) -> None:
        models = selection.summary().table("other").column(vocabulary.TREATMENT_MODEL_COLUMN)
        assert models[0].text == "intercept only"
        assert all(cell.text != "intercept only" for cell in models[1:])

    def test_the_footer_reports_only_the_quantity_the_selector_observed(self, selection) -> None:
        """The omitted candidates have different causal roles under the instrument law."""
        # Re-measured for the in-sample fit CTMLE_KWARGS now runs (the fold and outcome-scale rules): the correctly
        # specified outcome model makes the empty propensity optimal in sample too, so
        # all three covariates, not two, are left out. See TestSelection's
        # test_the_right_outcome_model_makes_the_empty_propensity_optimal for why an
        # empty selection is the expected answer on this process.
        assert selection.dropped == ("W1", "W2", "W3")
        footer = selection.summary().note("left_out").text
        assert "leaves out W1, W2, W3." in footer
        assert "cross-validated criterion of the adjusted outcome predictions" in footer
        assert "does not show why a covariate was left out" in footer
        assert "bias" not in footer
        assert "variance" not in footer

    @pytest.mark.parametrize("design", ["shared", "per_arm"])
    def test_the_outcome_adaptive_treatment_risk_is_the_weighted_deviance(
        self, instrument_frame, design: str
    ) -> None:
        """``strategy='oat'`` reports its own deviance, and no selector path reaches it.

        :meth:`CTMLE._outcome_adaptive_nuisances` builds the mechanism itself rather than
        scoring candidates, so ``_Selector._candidate`` never runs and the selector's own
        deviance check above says nothing about this number. The mechanism is fitted on the
        weights either way, so the estimate does not move when the reported risk loses its
        weight factor. That leaves this the only check that can see it.
        """
        result = (
            CTMLE(**{**TMLE_KWARGS, "strategy": "oat", "oat_design": design})
            .fit(_weighted(instrument_frame), outcome="Y", treatment="A", weights="weight")
            .single()
        )
        selection = result.extra["ctmle"]
        data = result.data
        propensity = result.nuisance.propensity
        assert selection.strategy == "oat"
        assert selection.design == design
        assert not np.allclose(data.weights, 1.0)
        if design == "per_arm":
            # The sum over arms of each binary mechanism's own deviance: arm a's mechanism
            # predicts 1{A = a}, and its column is not the complement of another arm's.
            per_arm = {}
            for arm in data.arm_codes:
                g = np.clip(propensity.arm(arm), 1e-12, 1.0 - 1e-12)
                hit = (data.treatment == arm).astype(float)
                per_arm[data.arm_label(arm)] = np.log(np.where(hit == 1.0, g, 1.0 - g))
            assert selection.treatment_risk_by_arm == pytest.approx(
                {label: float(-np.sum(data.weights * row)) for label, row in per_arm.items()},
                rel=1e-12,
            )
            deviance = sum(per_arm.values())
            assert selection.treatment_risk == pytest.approx(
                float(-np.sum(data.weights * deviance)), rel=1e-12
            )
            assert selection.treatment_risk != pytest.approx(float(-np.sum(deviance)), rel=1e-6)
            return
        columns = np.array([propensity.column_for(float(arm)) for arm in data.treatment], dtype=int)
        observed = np.clip(propensity.values[np.arange(data.n), columns], 1e-12, 1.0)
        deviance = np.log(observed)
        assert selection.treatment_risk_by_arm is None
        assert selection.treatment_risk == pytest.approx(
            float(-np.sum(data.weights * deviance)), rel=1e-12
        )
        assert selection.treatment_risk != pytest.approx(float(-np.sum(deviance)), rel=1e-6)


class TestValidation:
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"strategy": "stepwise"}, "strategy must be"),
            ({"strategy": "discrete"}, "needs an explicit candidates"),
            ({"candidates": [("W1",)]}, "only applies to strategy='discrete'"),
            ({"ordering": ["W1"]}, "only applies to strategy='ordered'"),
            ({"selection_folds": 1}, "selection_folds must be at least 2"),
            ({"selection_inner_folds": 1}, "selection_inner_folds must be at least 2"),
            ({"loss": "hinge"}, "loss must be"),
            ({"preorder": "marginal"}, "preorder must be"),
            ({"preorder": "logistic"}, "only applies to strategy='ordered'"),
            (
                {
                    "strategy": "ordered",
                    "ordering": ["W1"],
                    "preorder": "logistic",
                },
                "cannot be combined",
            ),
            ({"cv_evaluation": True}, "canonical CV-TMLE selection"),
            ({"targeting_scheme": "fold"}, "published pooled"),
            ({"selection_estimand": "att"}, "selection_estimand must be one of"),
        ],
    )
    def test_bad_settings_are_rejected_at_construction(
        self, kwargs: dict[str, object], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            CTMLE(**kwargs)

    def test_conditional_estimands_are_refused_with_an_explanation(self, instrument_frame) -> None:
        estimator = CTMLE(**{**FAST_KWARGS, "estimands": ("ate", "att")})
        with pytest.raises(ValueError, match="does not support estimand"):
            estimator.fit(instrument_frame, outcome="Y", treatment="A").single()

    def test_controlled_direct_effect_composition_is_refused(self) -> None:
        frame, _ = make_cde(n=100, seed=4)
        with pytest.raises(CapabilityError, match="does not compose either collaborative strategy"):
            CTMLE(**CTMLE_KWARGS).fit(frame, outcome="Y", treatment="A", intermediate="Z")

    def test_the_target_estimand_must_be_reported(self, instrument_frame) -> None:
        estimator = CTMLE(**{**FAST_KWARGS, "estimands": ("ey1",), "selection_estimand": "ate"})
        with pytest.raises(MethodConfigurationError, match="not among the requested estimands"):
            estimator.fit(instrument_frame, outcome="Y", treatment="A").single()

    def test_an_ordering_must_name_every_covariate(self, instrument_frame) -> None:
        estimator = CTMLE(**{**CTMLE_KWARGS, "strategy": "ordered", "ordering": ["W1", "W2"]})
        with pytest.raises(ValueError, match="must cover every covariate"):
            estimator.fit(instrument_frame, outcome="Y", treatment="A").single()

    def test_an_ordering_cannot_name_an_unknown_covariate(self, instrument_frame) -> None:
        estimator = CTMLE(**{**CTMLE_KWARGS, "strategy": "ordered", "ordering": ["W1", "W2", "W9"]})
        with pytest.raises(ValueError, match="unknown covariate"):
            estimator.fit(instrument_frame, outcome="Y", treatment="A").single()


#: The most the recorded penalized selection risk may rise, below which a "rise" would be
#: float noise rather than the documented behaviour.  Declared before the run that measured
#: it: the greedy path on ``make_instrument(n=800, seed=11)`` rises by 0.0110 at its last
#: step, two orders of magnitude above this floor.
MINIMUM_RISK_RISE = 1e-4


class TestTheRecordedRiskMayRiseWhileTheLossMayNot:
    """RM12's second witness: pin the documented asymmetry in both directions.

    ``CTMLESelection.train_risk`` and the module docstring say that the unpenalized
    likelihood fluctuation cannot worsen its own loss, while the recorded penalized
    selection risk can rise. The audit recorded in roadmap row RM12 found that this
    matches van der Laan and Gruber (2010), Section 2.3, and the pinned R ``ctmle``
    construction, so the source and the docstrings say it and the path itself does not
    change.

    Both halves are asserted. A test that only checked the rise would pass against an
    implementation whose *loss* had also started rising, which is the defect the
    docstring's first clause rules out.
    """

    @pytest.fixture(scope="class")
    def selection(self):  # type: ignore[no-untyped-def]
        # ``seed=11`` is the declared law. Every seed tried showed the rise; this one
        # also has a strictly decreasing loss, so neither half of the claim needs a
        # tolerance to hold.
        frame, _ = make_instrument(n=800, seed=11)
        covariates = [name for name in frame.columns if name.startswith("W")]
        result = (
            linear_ctmle(
                "greedy",
                selection_folds=3,
                selection_inner_folds=2,
                estimands=("ate",),
                selection_estimand="ate",
            )
            .fit(frame, outcome="Y", treatment="A", covariates=covariates)
            .single()
        )
        return result.extra["ctmle"]

    def test_the_recorded_penalized_risk_rises_along_the_path(self, selection) -> None:
        risk = np.asarray(selection.train_risk, dtype=float)
        steps = np.diff(risk)
        assert np.any(steps > MINIMUM_RISK_RISE), risk.tolist()

    def test_the_unpenalized_loss_does_not_rise(self, selection) -> None:
        loss = np.asarray(selection.train_loss, dtype=float)
        # The other direction of the documented claim, and the reason the rise above is
        # not a defect: the fluctuation is unpenalized and cannot worsen its own loss.
        assert np.all(np.diff(loss) <= 0.0), loss.tolist()

    def test_the_docstring_states_both_halves(self) -> None:
        """The behaviour is only documented if the docstring a reader reaches says it.

        Whitespace is normalised because both sentences wrap, and a line break is not a
        change to what the docstring says.
        """
        fields = " ".join((CTMLESelection.__doc__ or "").split())
        module = " ".join((ctmle_module.__doc__ or "").split())
        assert "The recorded penalized risk may therefore increase." in fields
        assert "cannot worsen its own loss" in module
        assert "the recorded penalized selection risk can rise" in module


#: A variant of :mod:`tests.discrete_law` on the same support, with a strong ``W -> A``
#: link.  ``W`` shifts the treatment probability from 0.2 to 0.8 and the outcome
#: probability by 0.1 per level, so the intercept-only working mechanism is far from the
#: treatment law while the outcome regression stays correct.  Every cell probability is a
#: multiple of ``1 / law.N``, so ``law.frame`` realises the law exactly.
INSTRUMENT_COUNTS = law.cell_counts(
    p_w=[0.4, 0.2, 0.4],
    g=[0.2, 0.5, 0.8],
    q=[[0.3, 0.5], [0.4, 0.6], [0.5, 0.7]],
)
INSTRUMENT_PROBS = INSTRUMENT_COUNTS / law.N

#: The largest share of the estimator's exact variance the working-mechanism diagnostic
#: may report.  The law fixes the ratio in closed form at 0.8896 / 1.4020 = 0.634522; no
#: sample draw enters it.  The bound was set after a prototype computed that value.  It
#: absorbs no noise, because there is none.  It only states how large a gap the test
#: calls material: the diagnostic misses at least a fifth of the variance.  A diagnostic
#: that were the estimator's variance reads 1, which the full-adjustment control shows.
WORKING_TO_EXACT_VARIANCE_BOUND = 0.8


class TestTheWorkingMechanismDiagnosticMissesTheExactVariance:
    r"""RM12's first witness, on a law the test holds in its hand.

    A ``discrete`` fit whose one candidate is the intercept-only mechanism, with a
    saturated outcome regression, is the saturated plug-in :math:`\Psi(P_n)` on any
    sample: the regression reproduces every cell mean, and a clever covariate that is
    constant within an arm leaves the fit's score at zero.  Its influence function is
    therefore the Gateaux derivative of :func:`tests.discrete_law.functional`, and its
    exact asymptotic variance is :math:`P_0 D^{*2}` from ``law.eif``.  The retained
    diagnostic is :math:`P_0 D^*(\bar Q_0, \pi)^2` at the marginal treatment rate
    :math:`\pi`, which ignores the association between ``A`` and ``W``.

    Every quantity is exact, so each assertion is an identity or a declared bound.  A
    mutation that made the diagnostic the estimator's variance drives the ratio to one
    and fails :meth:`test_the_diagnostic_is_a_fraction_of_the_exact_variance`.  A
    mutation that dropped the refusal stamp fails
    :meth:`test_the_fit_carries_the_refusal`.  ``tests/e2e/test_ctmle.py`` keeps the HC0
    comparison on ``make_instrument(n=2000, seed=44)`` as corroboration on a continuous
    law.
    """

    @staticmethod
    def _fit(frame: Any, candidates: tuple[tuple[str, ...], ...]) -> Any:
        return (
            CTMLE(
                strategy="discrete",
                candidates=candidates,
                # A fully grown tree on (A, W) has six leaves, one per cell, so it is the
                # saturated regression. On W alone it is the saturated mechanism.
                outcome_learner=DecisionTreeClassifier(random_state=0),
                treatment_learner=DecisionTreeClassifier(random_state=0),
                cross_fit=False,
                selection_folds=3,
                selection_inner_folds=2,
                estimands=("ate",),
                selection_estimand="ate",
                simultaneous=False,
                random_state=0,
            )
            .fit(frame, outcome="Y", treatment="A", covariates=["W"])
            .single()
        )

    @pytest.fixture(scope="class")
    def intercept_only(self) -> Any:
        return self._fit(law.frame(INSTRUMENT_COUNTS), ((),))["ate"]

    @pytest.fixture(scope="class")
    def exact_variance(self) -> float:
        curve = law.eif("ate", probs=INSTRUMENT_PROBS)
        return float(np.sum(INSTRUMENT_PROBS.reshape(-1) * curve**2))

    @pytest.fixture(scope="class")
    def working_variance(self) -> float:
        r""":math:`P_0 D^*(\bar Q_0, \pi)^2`, written longhand from the cell probabilities."""
        nuisances = law.DiscreteLaw(INSTRUMENT_PROBS)
        rate = INSTRUMENT_PROBS[:, 1, :].sum()
        truth = float(law.functional(INSTRUMENT_PROBS, "ate"))
        curve = np.array(
            [
                (a / rate - (1 - a) / (1 - rate)) * (y - nuisances.q[w, a])
                + nuisances.q[w, 1]
                - nuisances.q[w, 0]
                - truth
                for w, a, y in law.SUPPORT
            ]
        )
        return float(np.sum(INSTRUMENT_PROBS.reshape(-1) * curve**2))

    @staticmethod
    def _reported_variance(estimate: Any) -> float:
        # The package divides the ddof=1 sample variance of the curve by n, so the
        # population second moment on an exact frame is the reported square times n - 1.
        # An admitted fit reports it under the arm leverage correction (X151-F5), which the
        # curve's own variance is without.
        multiplier = 1.0 if estimate.leverage is None else estimate.leverage.multiplier
        return float(estimate.plugin_std_error**2 / multiplier * (law.N - 1))

    def test_the_fit_is_the_saturated_plug_in(self, intercept_only: Any) -> None:
        """What makes ``law.eif`` the estimator's influence function, on two samples."""
        truth = float(law.functional(INSTRUMENT_PROBS, "ate"))
        assert intercept_only.psi == pytest.approx(truth, abs=1e-12)

        # On a resample the empirical law is no longer the declared one, and the fit
        # must still be the plug-in at that empirical law. An exact frame alone could not
        # separate the plug-in from an estimator that happens to be right at P_0.
        resample = (
            law.frame(INSTRUMENT_COUNTS)
            .sample(n=800, replace=True, random_state=3)
            .reset_index(drop=True)
        )
        empirical = law.empirical_probs(resample)
        assert np.max(np.abs(empirical - INSTRUMENT_PROBS)) > 1e-3
        refit = self._fit(resample, ((),))["ate"]
        assert refit.psi == pytest.approx(float(law.functional(empirical, "ate")), abs=1e-12)

    def test_the_fit_carries_the_refusal(self, intercept_only: Any) -> None:
        assert intercept_only.inference == "working_mechanism_plugin"
        with pytest.raises(CapabilityError) as raised:
            _ = intercept_only.ci
        assert WORKING_MECHANISM.reason in str(raised.value)

    def test_the_diagnostic_is_the_working_mechanism_variance(
        self, intercept_only: Any, working_variance: float
    ) -> None:
        assert self._reported_variance(intercept_only) == pytest.approx(working_variance, rel=1e-10)

    def test_the_diagnostic_is_a_fraction_of_the_exact_variance(
        self, intercept_only: Any, exact_variance: float
    ) -> None:
        ratio = self._reported_variance(intercept_only) / exact_variance
        assert ratio <= WORKING_TO_EXACT_VARIANCE_BOUND, ratio

    def test_the_full_adjustment_control_reaches_the_exact_variance(
        self, exact_variance: float
    ) -> None:
        """The instrument reads one when the mechanism is the treatment law.

        Without this control a diagnostic that fell short on every law would pass the
        bound above. With the saturated mechanism on ``W`` the fitted ``g`` is the
        treatment law, the curve is the EIF, and the ratio is one to rounding.
        """
        control = self._fit(law.frame(INSTRUMENT_COUNTS), (("W",),))["ate"]
        ratio = self._reported_variance(control) / exact_variance
        assert ratio == pytest.approx(1.0, abs=1e-10)
        # Its one candidate is the full adjustment set, so the fit is admitted, and the
        # standard error it reports is the one that reaches the exact variance.
        assert control.inference == "influence_curve"
        assert control.std_error == control.plugin_std_error
