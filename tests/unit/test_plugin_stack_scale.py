r"""The streamed plug-in :math:`\nu^2` path against the frozen path, on fitted results (X143 part 4).

``tests/unit/_plugin_stack_frozen`` holds the plug-in path before X143 part 4: the unstreamed
``_stacks``, the term, ``truncation_refusal`` and the dense engine.  Each whole-path test here
reads :func:`~cleverly.sensitivity.omitted_variable.sensitivity_elements` once with the shipped
path and once with the frozen ``plugin_mechanism_term`` in its place, and asserts equal refusal
keys and texts and every value within :data:`PATH_RTOL`.  At the sizes of these fits every
pass of the shipped path is one row block, so the whole-path and ``_stacks`` tests also run with
:func:`~cleverly.sensitivity._second_order.rows_per_block` patched to 7 and 64 rows
(:data:`BLOCKS`): the probabilities and score, the information, the rank, the gradient, the
term's own pass and the engine then each read many blocks, cluster boundaries included.
:class:`TestTheMultiBlockControl` keeps that parametrization from becoming vacuous.

A value that is analytically zero, the correction of a known mechanism's ATE, is a rounding zero
on both paths, so its own magnitude is no scale.  Where the frozen correction is below
:data:`ROUNDING_ZERO` times :math:`\nu^2`, both corrections must lie below that line instead.

**The results contract.**  The domain is a checkable quantity: :math:`\kappa`, the largest
condition number of a fold's information.  At :math:`\kappa \le 10^4` the two paths agree to
rounding.  Above it, the dense engine's eigendecomposition of the sandwich carries an error of
order :math:`\epsilon\kappa`, and the block engine's Cholesky factor and its reduced
eigenproblem do not: a rescaled covariate leaves the shipped correction unchanged.
:class:`TestTheScaleInvariance` is that witness, and its control is the frozen path, whose
correction moves.

:class:`TestTheStacks` checks the pieces of ``_stacks`` that changed: the rank by a row-blocked
QR, the route by condition number to Cholesky or to ``_pseudo_inverse``, the per-block design,
and the gradient of the term.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly.sensitivity._mechanism_stack as ms
import cleverly.sensitivity._second_order as so
import cleverly.sensitivity.omitted_variable as ov
import tests.unit._plugin_stack_frozen._mechanism_stack as frozen
import tests.unit.test_omitted_variable_plugin_refusals as refusals
import tests.unit.test_omitted_variable_plugin_second_order as w
from cleverly.estimators import TMLE
from cleverly.learners._sklearn_logistic import logistic_regression

#: The tolerance of every value of the shipped path against the frozen one, inside the
#: contract's domain: relative to the value, and for a curve relative to its largest entry.
#: The largest deviation measured on the agreement cells was 9.4e-14.
PATH_RTOL = 1e-10

#: The contract's domain: the largest fold condition number at which the paths agree to rounding.
KAPPA_DOMAIN = 1e4

#: A correction below this multiple of ``nu2`` is a rounding zero.  The known mechanism's ATE
#: correction measures about 1e-18 against ``nu2`` near 1; a nonzero correction is above 1e-3.
ROUNDING_ZERO = 16 * np.finfo(float).eps

#: Rows per block forced on the shipped path: ``None`` keeps :func:`rows_per_block`, which at
#: these sizes is one block; 7 and 64 split every pass.
BLOCKS = (None, 7, 64)


@contextlib.contextmanager
def row_blocks(block: int | None) -> Iterator[None]:
    """Every streamed pass of the shipped path in blocks of ``block`` rows."""
    with pytest.MonkeyPatch.context() as patch:
        if block is not None:
            patch.setattr(ms, "rows_per_block", lambda width: block)
            patch.setattr(so, "rows_per_block", lambda width: block)
        yield


@pytest.fixture(params=BLOCKS, ids=lambda b: f"block-{b or 'default'}")
def block(request: pytest.FixtureRequest) -> Iterator[int | None]:
    with row_blocks(request.param):
        yield request.param


def frozen_term(*arguments: Any) -> Any:
    """The frozen ``plugin_mechanism_term``, with its records in the package's classes."""
    out = frozen.plugin_mechanism_term(*arguments)
    if isinstance(out, frozen.MechanismRefusal):
        return ms.MechanismRefusal(**dataclasses.asdict(out))
    refusal = (
        None if out.refusal is None else ms.MechanismRefusal(**dataclasses.asdict(out.refusal))
    )
    return ms.MechanismTerm(out.values, correction=out.correction, refusal=refusal)


@contextlib.contextmanager
def frozen_path() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ov, "plugin_mechanism_term", frozen_term)
        yield


def both(result: Any, estimand: str) -> tuple[Any, Any]:
    """The plug-in elements on the shipped path and on the frozen path."""
    head = ov.sensitivity_elements(result, estimand, nu2_estimator="plugin")
    with frozen_path():
        main = ov.sensitivity_elements(result, estimand, nu2_estimator="plugin")
    return head, main


def _deviation(new: Any, old: Any) -> float:
    if new is None or old is None:
        assert new is None and old is None
        return 0.0
    new, old = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    return float(np.max(np.abs(new - old))) / max(float(np.max(np.abs(old))), 1e-300)


def assert_same_path(result: Any, estimand: str) -> Any:
    """Equal refusal keys and texts, and every value within :data:`PATH_RTOL`."""
    head, main = both(result, estimand)
    assert (head.limit_refusal is None) == (main.limit_refusal is None)
    if main.limit_refusal is not None:
        assert head.limit_refusal == main.limit_refusal
    for name in ("nu2", "psi_nu2", "psi_max_bias"):
        assert _deviation(getattr(head, name), getattr(main, name)) <= PATH_RTOL, name
    if main.nu2_correction is not None and _rounding_zero(main):
        assert head.nu2_correction is not None and _rounding_zero(head), head.nu2_correction
    else:
        assert _deviation(head.nu2_correction, main.nu2_correction) <= PATH_RTOL
    return head


def _rounding_zero(elements: Any) -> bool:
    return abs(elements.nu2_correction) <= ROUNDING_ZERO * abs(elements.nu2)


def largest_condition(result: Any) -> float:
    """``kappa``: the largest condition number of a fold's information, as ``_stacks`` forms it."""
    worst = 0.0
    for fold in _fold_stacks(result):
        values = np.linalg.eigvalsh(fold.information)
        worst = max(worst, float(values[-1] / values[0]))
    return worst


# ------------------------------------------------------------------------------------ fits


@functools.cache
def three_arm_fit() -> Any:
    """Two folds, three arms, every estimand group of both contrasts, all six corrected.

    The bounds are wide, as the registered study's three-arm scenarios declare: at the
    default bounds a fitted logit of this fit lies near one, and five of the six refuse.
    """
    return refusals.fit_three_arm(estimands=("ate", "att", "atc"), g_bounds=(0.005, 0.995))


@functools.cache
def clustered_fit() -> Any:
    """The wiring frame in 100 clusters of 10 rows, cross-fitted on the clusters."""
    frame = w.wiring_frame(1000, 3)
    frame["cluster"] = np.arange(1000) // 10
    return (
        TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=logistic_regression(C=np.inf, max_iter=2000),
            cross_fit=True,
            n_folds=5,
            q_bounds=(-20.0, 20.0),
            g_bounds=(0.01, 0.99),
            estimands=("ate", "att"),
            simultaneous=False,
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A", id="cluster")
        .single()
    )


@functools.cache
def deficient_fit() -> Any:
    """Unpenalized, with a covariate equal to the sum of two others: the QR rank is 3 of 4."""
    frame = w.wiring_frame(1000, 3)
    frame["W3"] = frame["W1"] + frame["W2"]
    return (
        TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=logistic_regression(C=np.inf, max_iter=2000),
            cross_fit=True,
            n_folds=5,
            q_bounds=(-20.0, 20.0),
            g_bounds=(0.01, 0.99),
            estimands=("ate", "att", "atc"),
            simultaneous=False,
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


@functools.cache
def known_fit() -> Any:
    """The wiring frame in sample with its own mechanism declared known: no mechanism term."""
    frame = w.wiring_frame(1000, 3)
    known = 1.0 / (1.0 + np.exp(-(0.2 + 0.4 * frame["W1"] - 0.3 * frame["W2"])))
    return (
        TMLE(
            outcome_learner=LinearRegression(),
            cross_fit=False,
            q_bounds=(-20.0, 20.0),
            estimands=("ate", "att", "atc"),
            simultaneous=False,
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A", treatment_probabilities=known.to_numpy())
        .single()
    )


@functools.cache
def separated_fit() -> Any:
    """``test_singular``'s fit: a covariate that separates the arms, ``kappa`` about 1e133."""
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=n)
    x = np.sign(x) * (np.abs(x) + 1.0)
    z = rng.normal(size=n)
    arm = (x > 0).astype(float)
    frame = pd.DataFrame(
        {"Y": 0.5 * arm + 0.3 * z + 0.5 * rng.normal(size=n), "A": arm, "X": 1000.0 * x, "Z": z}
    )
    return refusals.fit_binary(
        logistic_regression(C=1e12, max_iter=10000, tol=1e-14), frame, g_bounds=(0.01, 0.99)
    )


@functools.cache
def scaled_fit(s: float, cross_fit: bool) -> Any:
    """The wiring fit with ``W1`` multiplied by ``s``: the same model, so the same bias."""
    frame = w.wiring_frame(1000, 3)
    frame["W1"] = frame["W1"] * s
    learner = logistic_regression(C=np.inf, solver="newton-cholesky", tol=1e-12, max_iter=500)
    return (
        TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=learner,
            cross_fit=cross_fit,
            n_folds=5,
            q_bounds=(-20.0, 20.0),
            g_bounds=(0.01, 0.99),
            estimands=("ate", "att"),
            simultaneous=False,
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


CELL_BOUNDS = [(0.3, 0.7), (0.15, 0.85), (0.1, 0.9)]
THREE_ARM = [f"{group}[{arm} vs 0.0]" for group in ("ate", "att", "atc") for arm in ("1.0", "2.0")]


@pytest.mark.usefixtures("block")
class TestTheWholePath:
    """The shipped path against the frozen one, inside the contract's domain, in row blocks."""

    @pytest.mark.parametrize("case", w.WIRING_CASES, ids=lambda c: f"{c[1]}-cf{int(c[0])}")
    def test_the_wiring_fits(self, case: tuple[bool, str]) -> None:
        result = w.wiring_fit(case[0])
        assert largest_condition(result) <= KAPPA_DOMAIN
        assert assert_same_path(result, case[1]).limit_refusal is None

    @pytest.mark.parametrize("bounds", CELL_BOUNDS, ids=str)
    def test_the_cell_fits(self, bounds: tuple[float, float]) -> None:
        """Clipped, near a bound and far from it: the three truncation outcomes."""
        assert_same_path(w.cell_fit(400, (0.2, 0.5), bounds), "ate")

    @pytest.mark.parametrize("estimand", THREE_ARM)
    def test_the_three_arm_fit(self, estimand: str) -> None:
        result = three_arm_fit()
        assert largest_condition(result) <= KAPPA_DOMAIN
        assert assert_same_path(result, estimand).nu2_correction is not None

    @pytest.mark.parametrize("estimand", ["ate", "att"])
    def test_the_clustered_fit(self, estimand: str) -> None:
        assert_same_path(clustered_fit(), estimand)

    @pytest.mark.parametrize("estimand", ["ate", "att", "atc"])
    def test_the_rank_deficient_fit(self, estimand: str) -> None:
        """The QR rank (3 of 4) runs, and the fold's null direction is ``_pseudo_inverse``'s."""
        assert_same_path(deficient_fit(), estimand)

    @pytest.mark.parametrize("estimand", ["ate", "att", "atc"])
    def test_the_known_mechanism(self, estimand: str) -> None:
        """No term; the ATE's correction is analytically zero, a rounding zero on both paths."""
        head = assert_same_path(known_fit(), estimand)
        assert _rounding_zero(head) == (estimand == "ate")

    def test_the_separated_fit_refuses_singular(self) -> None:
        """C7: both paths refuse ``singular``, with the same condition number in the text."""
        head = assert_same_path(separated_fit(), "ate")
        assert head.limit_refusal.key == "singular"


def first_block_score(original: Any) -> Any:
    """The mutation: ``_probabilities_and_score`` sums the score of the first row block only."""

    def mutated(
        design: Any, theta: Any, treatment_index: Any, train: Any, weights: Any, k: int
    ) -> Any:
        probabilities, _ = original(design, theta, treatment_index, train, weights, k)
        first = ms.rows_per_block((k - 1) * design.shape[1])
        train = ms._index(train)
        _, score = original(design, theta, treatment_index, train[train < first], weights, k)
        return probabilities, score

    return mutated


class TestTheMultiBlockControl:
    """A block lost from a streamed sum shows only when a pass has more than one block.

    With the score of the first block only, the shipped path refuses ``score_not_zero`` at 64
    rows per block where the frozen path corrects; at the default block the mutation is
    invisible, which is why :data:`BLOCKS` splits the passes.
    """

    @pytest.mark.parametrize("case", w.WIRING_CASES, ids=lambda c: f"{c[1]}-cf{int(c[0])}")
    def test_a_score_of_the_first_block_only_refuses(self, case: tuple[bool, str]) -> None:
        result = w.wiring_fit(case[0])
        with row_blocks(64):
            assert assert_same_path(result, case[1]).limit_refusal is None
        mutated = first_block_score(ms._probabilities_and_score)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ms, "_probabilities_and_score", mutated)
            with row_blocks(None):
                assert_same_path(result, case[1])
            with row_blocks(64):
                head, main = both(result, case[1])
        assert main.limit_refusal is None
        assert head.limit_refusal is not None
        assert head.limit_refusal.key == "score_not_zero"


# ------------------------------------------------------------------------------ invariance

#: The scales of ``W1``: inside the domain, and two above it where both paths still pass
#: ``_stacks`` (``kappa`` about 9e8 and 3.7e9).
SCALES = (3e4, 6e4)

#: The largest drift of the shipped correction from its ``s = 1`` value.  Measured 1.4e-13.
INVARIANCE_RTOL = 1e-10

#: The floor of the frozen correction's drift at ``s = 6e4``.  Measured 6.2e-8 to 9.5e-7.
EIGEN_DRIFT_FLOOR = 1e-8

#: ``psi_nu2`` of a fold above ``ROUTE_LIMIT`` is formed from ``_pseudo_inverse``, as on main,
#: but from an information formed by another formula (a weighted syrk in row blocks, where main
#: takes one GEMM).  A difference of order eps in the information reaches ``psi_nu2`` multiplied
#: by ``kappa``, so the two agree to a multiple of ``kappa * eps``, not to a fixed tolerance.
#: Measured 3.5e-15 on CI's 3.13 build and 4.0e-7 on its 3.11 build at ``kappa`` 3.7e9, which
#: is 4.9 ``kappa * eps``.  Which route a fold takes is pinned by ``spied("_pseudo_inverse")``
#: in ``TestTheStacks``.
ROUTED_ROUNDING = 64.0

INVARIANCE_CASES = [(cf, estimand) for cf in (False, True) for estimand in ("ate", "att")]


class TestTheScaleInvariance:
    """D1: a covariate on another scale is the same model, so the correction is unchanged."""

    @pytest.mark.parametrize("case", INVARIANCE_CASES, ids=lambda c: f"{c[1]}-cf{int(c[0])}")
    def test_the_correction_does_not_move(self, case: tuple[bool, str]) -> None:
        cross_fit, estimand = case
        base = scaled_fit(1.0, cross_fit)
        assert largest_condition(base) <= KAPPA_DOMAIN
        head_base, main_base = both(base, estimand)
        for s in SCALES:
            result = scaled_fit(s, cross_fit)
            kappa = largest_condition(result)
            assert KAPPA_DOMAIN < kappa <= ms.CONDITION_LIMIT, (s, kappa)
            head, main = both(result, estimand)
            assert head.limit_refusal is None and main.limit_refusal is None
            drift = abs(head.nu2_correction / head_base.nu2_correction - 1.0)
            assert drift <= INVARIANCE_RTOL, (s, drift)
            routed = ROUTED_ROUNDING * kappa * np.finfo(float).eps
            assert _deviation(head.psi_nu2, main.psi_nu2) <= routed, (s, kappa)
        # The control: the eigen route's correction moves with the condition number.
        main_drift = abs(main.nu2_correction / main_base.nu2_correction - 1.0)
        assert main_drift > EIGEN_DRIFT_FLOOR


# ---------------------------------------------------------------------------------- _stacks


def _rank_design(kind: str, delta: float, rng: np.random.Generator) -> np.ndarray:
    n, d = 6000, 40
    x = np.column_stack([np.ones(n), rng.normal(size=(n, d - 1))])
    if kind == "duplicate":
        x[:, -1] = x[:, 1]
    elif kind == "onehot":
        x[:, -4:] = np.eye(4)[rng.integers(0, 4, n)]  # sums to the intercept
    elif kind == "near":
        x[:, -1] = x[:, 1] + delta * rng.normal(size=n)
    return x


#: The 14 rank designs: random, a duplicated column, a one-hot block beside the intercept, and
#: one column near another at relative distances 1e-2 to 1e-14.
RANK_CASES = [("random", 0.0), ("duplicate", 0.0), ("onehot", 0.0)] + [
    ("near", 10.0**-e) for e in (2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14)
]


@functools.cache
def rank_designs() -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(3)
    designs = [_rank_design(kind, delta, rng) for kind, delta in RANK_CASES]
    weights = rng.uniform(0.2, 3.0, 6000)
    return [(x, weights) for x in designs]


def _gram_rank(a: np.ndarray) -> int:
    """The rank of ``a' a``: the mutation of the QR rank."""
    return int(np.linalg.matrix_rank(a.T @ a, hermitian=True))


@contextlib.contextmanager
def spied(name: str) -> Iterator[list[Any]]:
    """Record each call of ``ms.<name>``."""
    calls: list[Any] = []
    original = getattr(ms, name)

    def spy(*arguments: Any, **keywords: Any) -> Any:
        calls.append(arguments)
        return original(*arguments, **keywords)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ms, name, spy)
        yield calls


def _fold_stacks(result: Any) -> list[Any]:
    nuisance = result.repeats[0].nuisance
    folds = ms._stacks(nuisance.treatment_fits, nuisance, result.data)
    assert isinstance(folds, list)
    return folds


def _frozen_stacks(result: Any) -> list[Any]:
    nuisance = result.repeats[0].nuisance
    folds = frozen._stacks(nuisance.treatment_fits, nuisance, result.data)
    assert isinstance(folds, list)
    return folds


class TestTheStacks:
    """The rank, the route to the inverse, the per-block design and the term's gradient."""

    def test_the_qr_rank_is_matrix_rank(self) -> None:
        """14 of 14 designs; the rank of the Gram matrix, as a mutation, misses five."""
        gram_misses = 0
        for x, weights in rank_designs():
            train = np.arange(x.shape[0])
            expected = int(np.linalg.matrix_rank(x * np.sqrt(weights)[:, None]))
            assert ms._design_rank(x, train, weights, block=1024) == expected
            gram_misses += _gram_rank(x * np.sqrt(weights)[:, None]) != expected
        assert gram_misses >= GRAM_MISSES

    def test_an_l2_penalty_skips_the_rank(self, block: int | None) -> None:
        ridge = refusals.fit_binary(LogisticRegression(max_iter=1000))
        with spied("_design_rank") as calls:
            _fold_stacks(ridge)
        assert calls == []
        with spied("_design_rank") as calls:
            _fold_stacks(w.wiring_fit(True))
        assert len(calls) == 5

    def test_a_well_conditioned_fold_uses_its_cholesky_factor(self, block: int | None) -> None:
        """Condition and count equal ``_pseudo_inverse``'s; the inverse is the factor's."""
        result = w.wiring_fit(True)
        with spied("_pseudo_inverse") as calls:
            folds = _fold_stacks(result)
        assert calls == []
        for fold, old in zip(folds, _frozen_stacks(result), strict=True):
            assert isinstance(fold.inverse, ms.CholeskyInverse)
            expected = fold.stack.dimension
            _, condition, above = ms._pseudo_inverse(fold.information, expected)
            values = np.linalg.eigvalsh(fold.information)
            assert values[-1] / values[0] == pytest.approx(condition, rel=1e-10)
            assert above == expected
            np.testing.assert_allclose(
                fold.inverse @ np.eye(expected), old.inverse, rtol=1e-10, atol=0
            )

    @pytest.mark.parametrize("route", ["condition", "rank", "cholesky"])
    def test_the_other_folds_use_pseudo_inverse(self, route: str, block: int | None) -> None:
        """Above ``ROUTE_LIMIT``, at deficient rank, or when Cholesky fails."""
        result = {
            "condition": lambda: scaled_fit(3e4, True),
            "rank": deficient_fit,
            "cholesky": lambda: w.wiring_fit(True),
        }[route]()
        with spied("_pseudo_inverse") as calls, pytest.MonkeyPatch.context() as patch:
            if route == "cholesky":

                def failing(matrix: Any) -> Any:
                    raise np.linalg.LinAlgError("not positive definite")

                patch.setattr(np.linalg, "cholesky", failing)
            folds = _fold_stacks(result)
        assert len(calls) == len(folds)
        for fold, old in zip(folds, _frozen_stacks(result), strict=True):
            assert fold.root is None
            # J_k is formed by another formula (a blocked syrk against main's GEMM), and the
            # pseudo-inverse carries that eps-level difference multiplied by the fold's
            # condition number.  Measured 1.3e-15 and 2.2e-15 on well-conditioned folds, and
            # 3.7e-7 on one CI build at the condition route's kappa (about 9e8), 1.9 kappa*eps.
            # The rank and Cholesky routes keep the fixed bound.
            bound = 1e-8
            if route == "condition":
                values = np.linalg.eigvalsh(fold.information)
                kappa = float(values[-1] / values[0])
                bound = max(bound, ROUTED_ROUNDING * kappa * np.finfo(float).eps)
            assert _deviation(fold.inverse, old.inverse) <= bound, route
            if old.null.size:
                np.testing.assert_allclose(
                    fold.null @ fold.null.T, old.null @ old.null.T, rtol=0, atol=1e-10
                )

    def test_the_fold_design_is_the_design(self) -> None:
        result = refusals.fit_binary(LogisticRegression(max_iter=1000))
        fit = result.repeats[0].nuisance.treatment_fits[0]
        covariates = np.asarray(result.data.covariates, dtype=float)
        design = ms.FoldDesign(fit, covariates)
        full = ms._design(fit, covariates)
        assert design.shape == full.shape
        np.testing.assert_array_equal(np.asarray(design), full)
        rows = np.array([3, 1, 4, 1, 5, 9, 2, 6])
        np.testing.assert_array_equal(design[rows], full[rows])
        np.testing.assert_array_equal(design[10:20], full[10:20])
        np.testing.assert_array_equal(design[:, [1]], full[:, [1]])

    def test_the_information_reads_any_row_order(self, block: int | None) -> None:
        """Rows in any order, with repeats, take the gathering branch of ``_row_blocks``."""
        result = w.wiring_fit(True)
        weights = np.asarray(result.data.weights, dtype=float)
        rng = np.random.default_rng(1)
        for fold in _fold_stacks(result):
            stack = fold.stack
            dense = frozen.LogisticStack(
                np.asarray(stack.design), stack.theta, stack.penalty, stack.probabilities
            )
            rows = rng.choice(fold.train, size=fold.train.size + 50)
            expected = dense.information(rows, weights)
            np.testing.assert_allclose(
                stack.information(rows, weights),
                expected,
                rtol=0,
                atol=ORDER_RTOL * np.abs(expected).max(),
            )

    @pytest.mark.parametrize("cross_fit", [False, True])
    def test_the_gradient_is_the_one_pass_sum(self, cross_fit: bool) -> None:
        """Summed in blocks of 7 rows, ``D_k`` equals the sum over every test row.

        Measured bit for bit with numpy's sequential axis-0 sum; the tolerance allows another
        summation order and still fails on a lost row, whose share is about 1e-3.
        """
        result = w.wiring_fit(cross_fit)
        data = result.data
        weights = np.asarray(data.weights, dtype=float)
        rng = np.random.default_rng(0)
        alpha = rng.normal(size=data.n)
        b = rng.normal(size=(data.n, 2))
        for fold in _fold_stacks(result):
            stack = fold.stack
            g = stack.probabilities
            inner = (b * g).sum(axis=1)
            t = g[:, 1:] * (b[:, 1:] - inner[:, None])
            test = fold.test
            coefficient = (weights[test] * 2.0 * alpha[test])[:, None] * t[test]
            design = np.asarray(stack.design)
            one_pass = (coefficient[:, :, None] * design[test][:, None, :]).sum(axis=0) / data.n
            blocked = ms._representer_gradient(stack, test, b, alpha, weights, block=7)
            np.testing.assert_allclose(
                blocked, one_pass, rtol=0, atol=GRADIENT_RTOL * np.abs(one_pass).max()
            )


#: Blocked sums against one-pass sums: reduction-order rounding only.
GRADIENT_RTOL = 1e-13

#: The information over rows in any order against the frozen dense sum: summation order only.
ORDER_RTOL = 1e-13


#: The rank designs the Gram rank misses: the five in the band of relative distances near
#: sqrt(eps), where the squared singular values fall under the Gram matrix's tolerance.
GRAM_MISSES = 5


def test_no_warning_is_raised_on_the_wiring_path() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ov.sensitivity_elements(w.wiring_fit(True), "ate", nu2_estimator="plugin")
