r"""The learned-rule truth of ``few-cluster-point-estimands`` (X54 (l) S-l1, plan 3.2).

The learned-rule fit's outcome learner is the study's declared arm, a logistic regression
(``C=1e6``) on :math:`(A, W_1, W_2, V)` with the treatment interactions :math:`A W_1`,
:math:`A W_2`, :math:`A V` (:func:`outcome_learner`). Its plug-in rule treats where the fitted
blip is positive, which off saturation is the half-space :math:`1\{z > 0\}` with
:math:`z = b_0 + b^\top (W_1, W_2, V)`, :math:`b_0` the coefficient on :math:`A` and :math:`b`
those on the interactions. Its value on a rule law is the exact half-space integral
:func:`~tests.studies.few_cluster_point_laws.rule_mean` (:func:`rule_law_value`).

The per-draw target is the fold average of the fold rules' values, weighted as the package
weights the fit's estimate (each fold's share of the weight mass for the stacked fit, ``1/V`` for
the fold-evaluated fit; :func:`fold_weights`), and the value of the one rule learned on all rows
for the in-sample fit.
:func:`harness` refits each fold's model through the package's ``fit_on_rows``, as
:func:`tests.studies._learned_rule_law.fold_rule` does, and refuses a draw whose refit rule
differs from the fit's on a validation row (rule L4).

**Saturation** (review 5 m1). Where both fitted logits exceed about 37 both predictions are
exactly 1.0, the package's plug-in rule (the argmax with a tie sent to arm 0) assigns arm 0,
and the half-space may assign arm 1. The harness checks on the fit's rows and on a fixed
reference sample of :data:`REFERENCE_ROWS` covariate rows that the half-space equals the
realized rule. On a fold where they differ it takes the realized rule's value by Monte Carlo
over :data:`FALLBACK_ROWS` rows of the law (Monte Carlo SE about 0.0005), and the truth records
how many folds fell back.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Final

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from cleverly.estimators._nuisance import fit_on_rows
from tests.studies import few_cluster_point_laws as laws
from tests.studies._learned_rule_law import HarnessMismatch, _blip

#: The covariate rows of the fixed reference sample the half-space is checked on.
REFERENCE_ROWS: Final[int] = 200_000
#: The rows of a realized rule's Monte Carlo value.
FALLBACK_ROWS: Final[int] = 1_000_000
#: The seeds of the reference sample and of the Monte Carlo fallback.
REFERENCE_SEED: Final[int] = 20261201
FALLBACK_SEED: Final[int] = 20261202


def with_interactions(design: np.ndarray) -> np.ndarray:
    """``[A, W, A * W]`` from the package's ``[A, W]`` design."""
    design = np.asarray(design, dtype=float)
    return np.hstack([design, design[:, :1] * design[:, 1:]])


def outcome_learner() -> Pipeline:
    """The declared outcome learner of the learned-rule fit (an estimator-isolating arm)."""
    return Pipeline(
        [
            ("interactions", FunctionTransformer(with_interactions)),
            ("model", LogisticRegression(C=1e6, max_iter=5000, tol=1e-10)),
        ]
    )


def half_space(model: Pipeline) -> tuple[float, np.ndarray]:
    """:math:`(b_0, b)` of a fitted :func:`outcome_learner` on ``[A, W1, W2, V]``."""
    coef = np.asarray(model.named_steps["model"].coef_, dtype=float).ravel()
    covariates = (coef.size - 1) // 2
    return float(coef[0]), coef[1 + covariates :]


def rule_law_value(b0: float, b: np.ndarray, spec: laws.PointLaw) -> float:
    """The value of :math:`1\\{b_0 + b^\\top (W_1, W_2, V) > 0\\}` on ``spec`` (exact)."""
    return laws.rule_mean(spec, (b0, *np.asarray(b, dtype=float).tolist(), 0.0))


@dataclasses.dataclass(frozen=True)
class RuleTruth:
    """The learned-rule truth of one fit.

    Parameters
    ----------
    truth : float
        The fit's fold-weighted average of the rules' values (:func:`fold_weights`; the one
        rule's value in sample).
    fold_values : tuple of float
        Each fold rule's value.
    fallbacks : int
        The folds whose half-space differs from the realized rule, valued by Monte Carlo.
    rows_checked : int
        The validation rows whose refit rule equals the fit's rule.
    """

    truth: float
    fold_values: tuple[float, ...]
    fallbacks: int
    rows_checked: int


@dataclasses.dataclass(frozen=True)
class _Sample:
    covariates: np.ndarray
    latent: np.ndarray
    size: np.ndarray


def _law_rows(spec: laws.PointLaw, rows: int, seed: int) -> _Sample:
    population = laws.population(spec)
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(rows, 4))
    size = rng.choice(np.array(population.sizes), size=rows, p=np.array(population.weights))
    return _Sample(g[:, :3], g[:, 3], size)


_REFERENCE: dict[str, np.ndarray] = {}


def reference_rows() -> np.ndarray:
    """The fixed reference covariate sample (standard normal :math:`(W_1, W_2, V)`)."""
    if "rows" not in _REFERENCE:
        rng = np.random.default_rng(REFERENCE_SEED)
        _REFERENCE["rows"] = rng.normal(size=(REFERENCE_ROWS, 3))
    return _REFERENCE["rows"]


def realized_value(model: Any, spec: laws.PointLaw, rows: int = FALLBACK_ROWS) -> float:
    """The realized plug-in rule's value by Monte Carlo over ``rows`` rows of the law."""
    sample = _law_rows(spec, rows, FALLBACK_SEED)
    treat = _blip(model, sample.covariates) > 0.0
    h1 = expit(laws.arm_logit(spec, 1.0, sample.covariates, sample.latent, sample.size))
    h0 = expit(laws.arm_logit(spec, 0.0, sample.covariates, sample.latent, sample.size))
    return float(np.mean(np.where(treat, h1, h0)))


def rule_value(model: Any, spec: laws.PointLaw, covariates: np.ndarray) -> tuple[float, bool]:
    """A fitted model's rule value and whether it fell back to Monte Carlo (review 5 m1)."""
    b0, b = half_space(model)
    for rows in (covariates, reference_rows()):
        if np.any((b0 + rows @ b > 0.0) != (_blip(model, rows) > 0.0)):
            return realized_value(model, spec), True
    return rule_law_value(b0, b, spec), False


def learned_rule_of(result: Any, label: str) -> np.ndarray:
    """The learned rule the fit used at every row: ``True`` where it treats."""
    regimes = result.nuisance.regimes
    column = list(regimes.names).index(label)
    return np.asarray(regimes.values[:, 1, column], dtype=float) > 0.5


def harness(result: Any, learner: Any, spec: laws.PointLaw, label: str) -> RuleTruth:
    """Refit each fold's model, check its rule against the fit's, and value it on ``spec``.

    Raises
    ------
    HarnessMismatch
        When a refit rule differs from the fit's rule on any validation row (rule L4).
    """
    data = result.data
    nuisance = result.nuisance
    covariates = np.asarray(data.covariates, dtype=float)
    design = np.asarray(data.treatment_design(), dtype=float)
    fitted = learned_rule_of(result, label)
    single = getattr(nuisance.folds, "is_single", False)
    values: list[float] = []
    fallbacks = 0
    checked = 0
    for fold, (train, test) in enumerate(nuisance.folds):
        rows = np.arange(data.n) if single else np.asarray(train)
        model = fit_on_rows(
            learner,
            design,
            np.asarray(data.outcome, dtype=float),
            np.asarray(data.weights, dtype=float),
            rows,
            "classification",
            None,
        )
        refit = _blip(model, covariates[test]) > 0.0
        disagree = int(np.sum(refit != fitted[test]))
        if disagree:
            raise HarnessMismatch(
                f"fold {fold}: the refit rule differs from the fit's rule on {disagree} of "
                f"{len(test)} validation rows"
            )
        checked += len(test)
        value, fell_back = rule_value(model, spec, covariates)
        values.append(value)
        fallbacks += int(fell_back)
    weights = fold_weights(result, len(values))
    truth = float(np.dot(weights, values))
    return RuleTruth(truth, tuple(values), fallbacks, checked)


def fold_weights(result: Any, folds: int) -> np.ndarray:
    """The weight of each fold's rule value in the fit's per-draw target, as the package
    records it (``LearnedRuleSplit.fold_weights``): the fold's share of the weight mass under
    the stacked report, ``1/V`` under the fold-evaluated report, 1 in sample (design review
    m2: an unweighted mean is the stacked target only when the folds' masses are equal).

    Raises
    ------
    ValueError
        When the fit records other than one split, or a fold count other than ``folds``.
    """
    splits = result.extra["learned_rule"].splits
    if len(splits) != 1:
        raise ValueError(f"the harness reads one split; the fit records {len(splits)}")
    weights = np.asarray(splits[0].fold_weights, dtype=float)
    if weights.size != folds:
        raise ValueError(f"the fit records {weights.size} fold weights for {folds} folds")
    return weights
