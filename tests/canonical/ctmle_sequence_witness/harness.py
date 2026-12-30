"""The package side of the R ``ctmle`` candidate-sequence witness.

``regenerate.py`` draws the fixture with :func:`draw_inputs` and screens each seed with the
functions here. ``tests/unit/test_ctmle_sequence_witness.py`` reruns them on the committed
inputs and compares them with R's outputs. One module serves both, so the screen and the
comparison read the same package path.

The comparison feeds R's own propensity arrays to the package's
:func:`~cleverly.estimators.ctmle._indexed_path` and its fluctuation, so it checks the
construction rule, the fluctuation and the final step, and not the solver. The solver has
its own rows (``g_tight.csv`` and the files beside it).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import CTMLE, PropensityArrays
from cleverly.estimators import ctmle as ctmle_module
from cleverly.learners._l1_logistic import default_penalty_grid
from cleverly.utils.bounds import expit

N = 1_000
COVARIATES = ("W1", "W2", "W3", "W4", "W5", "W6")
FOLDS = 5
GRID_SIZE = 20
#: The grid spans this share of the unweighted ``lambda_max``, top and bottom. The bottom
#: stays above the end of R's default path, ``lambda_max * 1e-4``, so ``predict(s=)``
#: never clamps (plan 1.4, quirk 4).
GRID_TOP = 0.9
GRID_BOTTOM = 0.002
G_BOUNDS = (0.025, 0.975)
#: R ``ctmle``'s ``alpha``, which bounds ``Q`` into ``[1 - alpha, alpha]`` (plan finding 7).
ALPHA = 0.995
#: The open interval that keeps both sides' ``Q`` bounds no-ops: the bounds themselves, as
#: both sides compute them.  ``1 - ALPHA`` is ``0.0050000000000000044`` in floating point, so
#: the literal ``0.005`` would pass a value that the low bound clipped.
Q_INTERIOR = (1.0 - ALPHA, ALPHA)
#: The range the initial ``Q`` must lie in.
Q_RANGE = (0.02, 0.98)
#: The tolerance of the estimates and losses, which inherit R's ``glm`` fluctuation.
GLM_TOLERANCE = 1e-6
#: R's ``glm.control()$epsilon``, the relative deviance change at which a fluctuation stops.
GLM_EPSILON = 1e-8
#: A deciding score gap, relative to the round's best score, must exceed this. It is 100
#: times the relative error a converged ``glm`` can leave in a score.
MARGIN = 100.0 * GLM_EPSILON
#: An accepted ``ctmleGeneral`` column must lie at this squared distance from every earlier
#: column of its block, so R's ``< 1e-5`` match (plan 1.4, quirk 5) finds it alone.
SEPARATION = 1e-4


def draw_inputs(seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """One fixture sample and its penalty grid.

    ``W1`` is an instrument, ``W2`` and ``W3`` are confounders, ``W4`` affects the outcome
    only, and ``W5`` and ``W6`` are noise. ``Q`` is main terms, and the outcome law has a
    ``W2 * W3`` term. ``A3`` and ``w`` serve the multinomial and the
    weighted solver rows only. ``Q0W`` and ``Q1W`` are the package's own initial fit, so the
    test refits them to the rounding of the machine's linear algebra.

    Parameters
    ----------
    seed : int
        The draw's seed.

    Returns
    -------
    tuple
        The inputs and the decreasing grid.
    """
    rng = np.random.default_rng(seed)
    w_matrix = rng.normal(size=(N, len(COVARIATES)))
    w1, w2, w3, w4 = (w_matrix[:, j] for j in range(4))
    # A strong instrument makes the least-penalized mechanisms poor fluctuation directions,
    # so the final step's argmin can fall inside the remaining penalties (W3).
    a_logit = 1.5 * w1 + 0.6 * w2 - 0.5 * w3
    a = (rng.uniform(size=N) < 1.0 / (1.0 + np.exp(-a_logit))).astype(int)
    # The ``W2 * W3`` term leaves the main-terms initial fit misspecified, so the
    # targeting steps have confounding to remove and the path accepts more than once.
    y_logit = 0.4 * a + 0.85 * (w2 + w2 * w3 + w3) + 0.3 * w4
    y = (rng.uniform(size=N) < 1.0 / (1.0 + np.exp(-y_logit))).astype(int)
    scores = np.column_stack([np.zeros(N), 0.8 * w1 + 0.4 * w2, -0.6 * w1 + 0.5 * w3])
    p3 = np.exp(scores - scores.max(axis=1, keepdims=True))
    p3 /= p3.sum(axis=1, keepdims=True)
    a3 = (rng.uniform(size=N)[:, None] > np.cumsum(p3, axis=1)).sum(axis=1)
    weights = rng.uniform(0.5, 2.0, size=N)
    fold = rng.permutation(np.arange(N) % FOLDS) + 1
    frame = pd.DataFrame({"Y": y, "A": a, "A3": a3, "w": weights, "fold": fold})
    for j, name in enumerate(COVARIATES):
        frame[name] = w_matrix[:, j]
    top = float(default_penalty_grid(w_matrix, a.astype(float))[0])
    grid = np.geomspace(GRID_TOP * top, GRID_BOTTOM * top, GRID_SIZE)
    initial = initial_outcome(frame)
    frame["Q0W"] = initial.arms[0.0]
    frame["Q1W"] = initial.arms[1.0]
    return frame, grid


class FixedLogit(ClassifierMixin, BaseEstimator):
    """A logistic model with declared coefficients: ``fit`` learns nothing.

    The prediction is ``expit(coef[0] + coef[1:] . x)``.  The replay of the registered study
    uses it to give the package R's own fits: the outcome GLM through its ``coef(glm)``, read
    on the design ``[A, W1, ..., Wp]`` the package passes an outcome learner, and the
    ``SL.glm`` terminal of ``build_gn_seq`` on the covariates.

    Parameters
    ----------
    coef : tuple of float
        The intercept, then one coefficient per design column.
    """

    def __init__(self, coef: tuple[float, ...] = ()) -> None:
        self.coef = coef

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> FixedLogit:
        """Check the design width and store the classes; the coefficients stay fixed.

        Parameters
        ----------
        X : array-like
            The design.
        y : array-like
            The 0/1 target, which is not read.
        sample_weight : array-like or None
            Not read.

        Returns
        -------
        FixedLogit
            This model.
        """
        del y, sample_weight
        width = np.asarray(X, dtype=float).shape[1]
        if width + 1 != len(self.coef):
            raise ValueError(f"{len(self.coef)} coefficients cannot read {width} design columns")
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """``[1 - p, p]`` with ``p = expit(coef[0] + coef[1:] . x)``.

        Parameters
        ----------
        X : array-like
            The design.

        Returns
        -------
        ndarray of float
            Two columns, ``P(y = 0)`` and ``P(y = 1)``.
        """
        p = linear_logit(self.coef, np.asarray(X, dtype=float))
        return np.column_stack([1.0 - p, p])


def linear_logit(coef: Sequence[float], x: np.ndarray) -> np.ndarray:
    """``expit(coef[0] + x @ coef[1:])``, the response of a logistic fit with an intercept.

    Parameters
    ----------
    coef : sequence of float
        The intercept, then one coefficient per column of ``x``.
    x : ndarray of float
        The ``(n, p)`` design.

    Returns
    -------
    ndarray of float
        One probability per row.
    """
    values = np.asarray(coef, dtype=float)
    return np.asarray(expit(values[0] + x @ values[1:]), dtype=float)


def _logistic() -> LogisticRegression:
    return LogisticRegression(C=1e6, max_iter=5000, tol=1e-12)


def estimator(
    frame: pd.DataFrame,
    *,
    split: Any = None,
    outcome_learner: Any = None,
    treatment_candidates: Sequence[Any] | None = None,
    treatment_learner: Any = None,
) -> CTMLE:
    """A ``learners`` fit with R's always-penalized construction criterion.

    ``penalty=True``, ``loss="loglik"``, ``alpha=0.995`` and the ``(0.025, 0.975)`` bounds
    match ``ctmleGeneral`` and ``ctmleGlmnet`` (plan 1.3).  The defaults are the fixture's:
    one placeholder array pair, main-terms logistic regressions, and the fixture's folds.

    Parameters
    ----------
    frame : pandas.DataFrame
        The sample, with ``Y``, ``A`` and the covariates.
    split : array-like or None
        The selection split, 0-based.  ``None`` reads the fixture's ``fold`` column.
    outcome_learner : estimator or None
        ``None`` is the unpenalized main-terms logistic regression.
    treatment_candidates : sequence or None
        ``None`` is one placeholder :class:`~cleverly.estimators.PropensityArrays` pair.
    treatment_learner : estimator or None
        The terminal.  ``None`` is the unpenalized main-terms logistic regression.

    Returns
    -------
    CTMLE
        The unfitted estimator.
    """
    if treatment_candidates is None:
        placeholder = np.full(len(frame), float(frame["A"].mean()))
        treatment_candidates = [PropensityArrays(full=placeholder, cv=placeholder)]
    return CTMLE(
        strategy="learners",
        treatment_candidates=list(treatment_candidates),
        selection_split=frame["fold"].to_numpy() - 1 if split is None else split,
        outcome_learner=_logistic() if outcome_learner is None else outcome_learner,
        treatment_learner=_logistic() if treatment_learner is None else treatment_learner,
        cross_fit=False,
        penalty=True,
        loss="loglik",
        alpha=ALPHA,
        g_bounds=G_BOUNDS,
        estimands=("ate",),
        simultaneous=False,
        random_state=0,
    )


@dataclass
class Capture:
    """What :func:`_captured` records of the fits made inside its block.

    Parameters
    ----------
    selectors : list
        The analysis-sample ``_Selector`` of each fit.
    paths : list of Path
        The traced analysis-sample path of each fit, when tracing was asked for.
    """

    selectors: list[Any]
    paths: list[Path]


@contextlib.contextmanager
def _captured(*, trace: bool = False) -> Iterator[Capture]:
    """Record the analysis-sample selector, and with ``trace`` its traced path.

    The trace wraps :func:`~cleverly.estimators.ctmle._indexed_path_iter` for the analysis
    sample only, so it records each try the construction scores there, in order.  The selection
    folds run the unwrapped function.  The traced construction gets no ``rebuild``, so every
    try keeps its arrays, which the estimates of a :class:`Path` read.
    """
    capture = Capture([], [])
    original = ctmle_module._Selector._indexed_candidates_iter
    construct = ctmle_module._indexed_path_iter

    def spy(self: Any, rows: Any, train: Any, tag: str) -> Any:
        if train is None:
            capture.selectors.append(self)
        if train is not None or not trace:
            return original(self, rows, train, tag)
        traced: list[Path] = []

        def whole(count: int, initial: Any, fluctuate: Any) -> list[Any]:
            return list(construct(count, initial, fluctuate))

        def recorded(count: int, initial: Any, fluctuate: Any, rebuild: Any = None) -> Any:
            del rebuild
            path = _trace(count, initial, fluctuate, whole)
            traced.append(path)
            return iter(path.candidates)

        with mock.patch.object(ctmle_module, "_indexed_path_iter", recorded):
            out = original(self, rows, train, tag)
        capture.paths.extend(traced)
        return out

    with mock.patch.object(ctmle_module._Selector, "_indexed_candidates_iter", spy):
        yield capture


def selector(frame: pd.DataFrame, **keywords: Any) -> Any:
    """The package's analysis-sample selector on one sample, with its initial fit.

    Parameters
    ----------
    frame : pandas.DataFrame
        The sample: the fixture inputs by default.
    **keywords : Any
        ``covariates=`` (default :data:`COVARIATES`), and the keywords of :func:`estimator`.

    Returns
    -------
    Any
        The ``_Selector`` of the analysis sample.
    """
    chooser, _ = traced_fit(frame, trace=False, **keywords)
    return chooser


def traced_fit(
    frame: pd.DataFrame,
    *,
    trace: bool = True,
    covariates: Sequence[str] = COVARIATES,
    **keywords: Any,
) -> tuple[Any, Path | None]:
    """Fit :func:`estimator` and return its analysis-sample selector and traced path.

    Parameters
    ----------
    frame : pandas.DataFrame
        The sample.
    trace : bool
        Whether to trace the analysis-sample construction.
    covariates : sequence of str
        The covariate columns.
    **keywords : Any
        The keywords of :func:`estimator`.

    Returns
    -------
    tuple
        The ``_Selector`` and the :class:`Path`, or ``None`` without ``trace``.
    """
    _, capture = _fit(frame, trace=trace, covariates=covariates, **keywords)
    return capture.selectors[0], capture.paths[0] if trace else None


def public_fit(
    frame: pd.DataFrame, *, covariates: Sequence[str] = COVARIATES, **keywords: Any
) -> tuple[Any, Any, Path]:
    """Fit :func:`estimator` and return its selection record, selector and traced path.

    The registered study's replay reads the ``learners`` path of the public fit this way
    (plan 3.4.2): the selection record gives the training losses, and the traced path the
    accepted indices, the estimates and the score of each try.

    Parameters
    ----------
    frame : pandas.DataFrame
        The sample.
    covariates : sequence of str
        The covariate columns.
    **keywords : Any
        The keywords of :func:`estimator`.

    Returns
    -------
    tuple
        The ``CTMLESelection``, the analysis-sample ``_Selector`` and the traced :class:`Path`.
    """
    result, capture = _fit(frame, trace=True, covariates=covariates, **keywords)
    return result.single().extra["ctmle"], capture.selectors[0], capture.paths[0]


def _fit(
    frame: pd.DataFrame, *, trace: bool, covariates: Sequence[str], **keywords: Any
) -> tuple[Any, Capture]:
    names = list(covariates)
    data = frame[["Y", "A", *names]]
    with _captured(trace=trace) as capture:
        result = estimator(frame, **keywords).fit(
            data, outcome="Y", treatment="A", covariates=names
        )
    if len(capture.selectors) != 1:
        raise RuntimeError(
            f"expected one analysis-sample selector, captured {len(capture.selectors)}"
        )
    if trace and len(capture.paths) != 1:
        raise RuntimeError(f"expected one traced path, captured {len(capture.paths)}")
    return result, capture


def initial_outcome(frame: pd.DataFrame) -> Any:
    """The package's initial outcome fit on the fixture rows."""
    return selector(frame).base.outcome


@dataclass(frozen=True)
class Path:
    """The package's indexed path on one candidate matrix.

    Parameters
    ----------
    candidates : list
        The ``_Candidate`` at each index.
    accepted : tuple of int
        The accepted indices, from 0.
    stopped : bool
        Whether the stop rule ended the construction.
    rounds : tuple of ndarray
        The scores of each round's tries.
    best : tuple of float
        The best score before each round.
    tries : tuple
        Every ``_Candidate`` the construction scored, in order, the off-path tries included:
        a round's tries that lost, and the tries of round 1 that an acceptance discarded.
    """

    candidates: list[Any]
    accepted: tuple[int, ...]
    stopped: bool
    rounds: tuple[np.ndarray, ...]
    best: tuple[float, ...]
    tries: tuple[Any, ...] = ()

    @property
    def estimates(self) -> np.ndarray:
        """The ATE of each index, on the outcome's scale."""
        return np.array([ate(candidate.targeted) for candidate in self.candidates])

    def likelihoods(self, y: np.ndarray) -> np.ndarray:
        """R's ``-sum(Y log Q* + (1 - Y) log(1 - Q*))`` at each index."""
        return np.array([negative_loglik(c.targeted.observed, y) for c in self.candidates])


def ate(fit: Any) -> float:
    return float(np.mean(fit.arms[1.0]) - np.mean(fit.arms[0.0]))


def negative_loglik(q: np.ndarray, y: np.ndarray) -> float:
    return float(-np.sum(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))


def _propensities(chooser: Any, columns: np.ndarray) -> list[Any]:
    return [
        chooser._array_propensity(k, PropensityArrays(full=column, cv=column))
        for k, column in enumerate(np.asarray(columns, dtype=float).T)
    ]


def indexed_path(chooser: Any, columns: np.ndarray) -> Path:
    """Run :func:`~cleverly.estimators.ctmle._indexed_path` on the columns of a matrix.

    Parameters
    ----------
    chooser : Any
        The analysis-sample ``_Selector``.
    columns : ndarray of float
        The ``(n, K)`` candidate propensities ``P(A = 1 | W)``, in index order.

    Returns
    -------
    Path
        The path, its accepted indices and the score of each try.
    """
    propensities = _propensities(chooser, columns)

    def fluctuate(index: int, initial: Any, n_steps: int) -> Any:
        return chooser._fluctuate(
            (), propensities[index], initial, chooser.all_rows, n_steps, str(index)
        )

    return _trace(len(propensities), chooser.base.outcome, fluctuate)


def _trace(count: int, initial: Any, fluctuate: Any, construct: Any = None) -> Path:
    """Run the indexed construction with ``fluctuate``, recording each try's score."""
    calls: list[tuple[int, int, float]] = []
    tries: list[Any] = []

    def recorded(index: int, start: Any, n_steps: int) -> Any:
        candidate = fluctuate(index, start, n_steps)
        calls.append((id(start), index, float(candidate.risk)))
        tries.append(candidate)
        return candidate

    rule = ctmle_module._indexed_path if construct is None else construct
    candidates = rule(count, initial, recorded)
    order: list[int] = []
    for key, _, _ in calls:
        if key not in order:
            order.append(key)
    starts = [min(index for key, index, _ in calls if key == each) for each in order]
    rounds = tuple(np.array([risk for key, _, risk in calls if key == each]) for each in order)
    accepted = [start - 1 for start in starts[1:]]
    best_before = [math.inf]
    for previous in rounds[:-1]:
        best_before.append(float(np.min(previous)))
    last = rounds[-1]
    choice = int(np.argmin(last))
    stopped = bool(last[choice] > best_before[-1])
    if not stopped:
        accepted.append(starts[-1] + choice)
    return Path(candidates, tuple(accepted), stopped, rounds, tuple(best_before), tuple(tries))


def final_step(
    chooser: Any, path: Path, internal: np.ndarray, final_columns: np.ndarray, selected: int
) -> tuple[int, float]:
    """The package's C-TMLE1 final step on R's explicit-lambda columns, as its ATE.

    Parameters
    ----------
    chooser : Any
        The analysis-sample ``_Selector``.
    path : Path
        The package path on R's internal arrays.
    internal : ndarray of float
        R's internal arrays, the candidates of ``path``.
    final_columns : ndarray of float
        R's explicit-lambda columns for each penalty below the selected one.
    selected : int
        The selected index, from 0.

    Returns
    -------
    tuple of (int, float)
        The final index, from 0, and its ATE.
    """
    index, candidate = final_candidate(chooser, path, internal, final_columns, selected)
    return index, ate(candidate.targeted)


def final_candidate(
    chooser: Any, path: Path, internal: np.ndarray, final_columns: np.ndarray, selected: int
) -> tuple[int, Any]:
    """The package's C-TMLE1 final step on R's explicit-lambda columns.

    Parameters
    ----------
    chooser : Any
        The analysis-sample ``_Selector``.
    path : Path
        The package path on R's internal arrays.
    internal : ndarray of float
        R's internal arrays, the candidates of ``path``.
    final_columns : ndarray of float
        R's explicit-lambda columns for each penalty below the selected one.
    selected : int
        The selected index, from 0.

    Returns
    -------
    tuple of (int, Any)
        The final index, from 0, and its candidate.
    """
    index, candidate, _ = final_options(chooser, path, internal, final_columns, selected)
    return index, candidate


def final_options(
    chooser: Any, path: Path, internal: np.ndarray, final_columns: np.ndarray, selected: int
) -> tuple[int, Any, list[Any]]:
    """The final step of :func:`final_candidate`, with every option it scored.

    A spy on ``_fluctuate`` records each option in order, so a caller can read the option
    losses that R's ``tmle_loss`` reports (``R/ctmle_glmnet.R``, line 323).

    Parameters
    ----------
    chooser : Any
        The analysis-sample ``_Selector``.
    path : Path
        The package path on R's internal arrays.
    internal : ndarray of float
        R's internal arrays, the candidates of ``path``.
    final_columns : ndarray of float
        R's explicit-lambda columns for each penalty below the selected one.
    selected : int
        The selected index, from 0.

    Returns
    -------
    tuple of (int, Any, list)
        The final index, from 0, its candidate, and each option in index order.
    """
    count = internal.shape[1]
    if final_columns.shape[1] != count - selected - 1:
        raise ValueError("one final column is needed for each penalty below the selected one")
    columns = np.column_stack([internal[:, : selected + 1], final_columns])
    propensities = _propensities(chooser, columns)
    chooser._indexed = (propensities, [()] * count, [str(k) for k in range(count)])
    options: list[Any] = []
    original = chooser._fluctuate

    def spy(*arguments: Any, **keywords: Any) -> Any:
        option = original(*arguments, **keywords)
        options.append(option)
        return option

    with mock.patch.object(chooser, "_fluctuate", spy):
        outcome = chooser.final_step(path.candidates, selected)
    if outcome is None:
        raise ValueError("the selected index is the last; R's type-1 final step errors there")
    index, candidate = outcome
    return index, candidate, options


def option_margin(options: Sequence[Any]) -> float:
    """The final step's deciding gap: second-smallest minus smallest loss, relative.

    Parameters
    ----------
    options : sequence
        The options :func:`final_options` records.

    Returns
    -------
    float
        The gap over ``max(1, |smallest|)``, or ``inf`` with one option.
    """
    losses = np.sort(np.array([float(option.loss) for option in options]))
    if losses.size < 2:
        return math.inf
    return float(losses[1] - losses[0]) / max(1.0, abs(float(losses[0])))


def separated(columns: np.ndarray, accepted: Sequence[int]) -> float:
    """The smallest squared distance from an accepted column to an earlier one of its block."""
    smallest = math.inf
    start = 0
    for index in accepted:
        for earlier in range(start, index):
            distance = float(np.sum((columns[:, index] - columns[:, earlier]) ** 2))
            smallest = min(smallest, distance)
        start = index + 1
    return smallest


def smallest_margin(path: Path) -> float:
    """The smallest deciding gap of any round, relative to the round's best score.

    A round's argmin decides against its second-best try. A round decides against the best
    score so far when it accepts or stops.
    """
    smallest = math.inf
    for scores, best in zip(path.rounds, path.best, strict=True):
        ordered = np.sort(scores)
        scale = max(1.0, abs(float(ordered[0])))
        if ordered.size > 1:
            smallest = min(smallest, float(ordered[1] - ordered[0]) / scale)
        if math.isfinite(best):
            smallest = min(smallest, abs(float(ordered[0]) - best) / scale)
    return smallest


def interior(path: Path, extra: Sequence[Any] = (), *, arms: bool = True) -> bool:
    """Whether every targeted ``Q`` lies strictly inside :data:`Q_INTERIOR`.

    A value at a bound fails, so a value that the package's ``alpha`` bound clipped fails.
    The check reads every try of ``path``, not only its candidates: a clipped try that lost
    its round, or that an acceptance discarded, still moved a score that decided the path.
    ``extra`` adds candidates outside the construction, such as the final step's options.
    With ``arms=False`` only the observed rows are read: the rows the fluctuation is fitted on.
    """
    low, high = Q_INTERIOR
    for candidate in (*path.candidates, *path.tries, *extra):
        fit = candidate.targeted
        for values in (fit.observed, *(fit.arms.values() if arms else ())):
            if not (np.all(values > low) and np.all(values < high)):
                return False
    return True
