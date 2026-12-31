"""The laws, the fit, the truth harness and the oracle SE of the RM30 learned-rule studies.

The RM30 section of ``docs/roadmap.md`` at ``4ce96cda`` declares everything here before any run: "The laws, and
the constants computed before the declaration", "The gated study", "Rules that both studies
follow" and "The fold-partition seeds".  Two registered studies share this module.
``learned-rule-cvtmle`` is gated, and ``learned-rule-cvtmle-boundary`` reports.

Every law draws ``W1 ~ U(-1, 1)`` and ``W2 ~ Bernoulli(0.5)``, a binary treatment with
``logit g0(1 | W) = 0.3 W1 - 0.2 W2``, and a binary outcome with
``logit Qbar0(a, W) = 0.2 + 0.5 W1 - 0.3 W2 + a b(W)``.  The laws differ in the blip ``b``.

The target of a fit is data-adaptive.  It is the average over the ten outer folds of the value
``Psi_d(P0) = E Qbar0(d(W), W)`` of the rule ``d_v`` learned on the training rows of fold ``v``.
Each replication therefore carries its own truth.  The harness refits each fold's rule on the
rows the fit learned it from, and it refuses the replication unless the refit gives the fit's
own rule on every validation row (rule L4).  The plug-in rule refits the outcome learner.  A
rule learner (``LearnedRule(loss="blip")`` or ``loss="weighted_classification"``) refits
through the package's own ``fit_fold_rule``, with the inner seed that the fit's record holds,
so the inner cross-fit, the pseudo-outcome and the rule learner are all reproduced.  For a
rule learner, rule L4 is therefore a reproducibility check of the record through the
package's code, not an independent check of the construction: the target is the value of
whatever rule was learned, and the construction's correctness rests on the unit witnesses
W-g2 and W-g4 in ``tests/unit/test_learned_rule_learners.py``.  It then integrates the value
of the refit rule by the trapezoid rule on 4,001 points of ``W1`` for each ``W2``, with the known
``Qbar0``.  The same quadrature gives the oracle standard error.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning as SklearnConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly._inference_status import CONSTANT_ARM_CELL_STATUS, CONSTANT_NODE_STATUS
from cleverly.estimators import TMLE
from cleverly.estimators._nuisance import fit_on_rows
from cleverly.exceptions import ConvergenceWarning as CleverlyConvergenceWarning
from cleverly.interventions import LearnedRule
from cleverly.interventions._rule_learners import (
    FoldRule,
    fit_fold_rule,
    inner_seed,
    pseudo_outcome,
)
from cleverly.interventions.base import RegimeSet
from cleverly.learners._fitting import as_target, fit_learner, predict_mean
from tests.studies.evidence import replication
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import replicate_seed, stream_seed

#: The outer folds of every fit.  At n = 2,000 each fold holds 200 rows, so the weights
#: ``1/V`` and ``n_v / n`` agree and the two variance forms coincide.
N_FOLDS = 10

#: The quadrature grid of ``W1`` on its support, the declared 4,001 points.
GRID = np.linspace(-1.0, 1.0, 4001)

#: The two values of ``W2``, each with probability one half.
W2_LEVELS = (0.0, 1.0)

#: The reported parameter of every fit.
ESTIMAND = "ey_learned_rule[learned rule]"

#: The outcome and the covariates, in the order the package builds the outcome design:
#: ``CausalData.treatment_design`` puts the treatment first, so a learner sees
#: ``(A, W1, W2)``.
COVARIATES = ("W1", "W2")

#: The two-sided 95% normal multiplier of every interval the study writes itself.
CRITICAL = 1.959963984540054

#: The blip ``b(W)`` of each declared law, on the logit scale, as a function of ``W1``.
BLIPS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "non_exceptional": lambda w1: 0.1 + 1.0 * w1,
    "misspecified_limit": lambda w1: 0.8 * w1 + w1**2 - 0.3,
    "weak_blip": lambda w1: 0.15 * w1,
    "exceptional": lambda w1: 0.0 * w1,
}

#: The warning classes a declared run counts in its ``solver_warnings`` column (rule L4):
#: the scikit-learn solver warning of a learner, and the package's own targeting warning.
SOLVER_WARNINGS: tuple[type[Warning], ...] = (SklearnConvergenceWarning, CleverlyConvergenceWarning)

#: The column names a row carries beside the shared schema.  ``oracle_se`` is descriptive,
#: and no rule reads it.  ``rule_rows_checked`` counts the validation rows whose refit rule
#: equals the fit's rule, which is every row of a replication that completed.
#: ``solver_warnings`` counts the warnings of the fit and of its truth refits, and no rule
#: reads it either (rule L4).
HARNESS_COLUMNS = ("oracle_se", "rule_rows_checked", "solver_warnings")


# --------------------------------------------------------------------------- the law


def blip(law: str, w1: np.ndarray) -> np.ndarray:
    """The law's blip ``b(W)`` on the logit scale."""
    return np.asarray(BLIPS[law](np.asarray(w1, dtype=float)), dtype=float)


def g0(w1: np.ndarray, w2: np.ndarray | float) -> np.ndarray:
    """``P(A = 1 | W)``, from ``logit g0 = 0.3 W1 - 0.2 W2``."""
    return np.asarray(expit(0.3 * np.asarray(w1, dtype=float) - 0.2 * np.asarray(w2)), dtype=float)


def qbar0(a: np.ndarray | float, w1: np.ndarray, w2: np.ndarray | float, law: str) -> np.ndarray:
    """``P(Y = 1 | A = a, W)``, from ``logit Qbar0 = 0.2 + 0.5 W1 - 0.3 W2 + a b(W)``."""
    w1 = np.asarray(w1, dtype=float)
    return np.asarray(
        expit(0.2 + 0.5 * w1 - 0.3 * np.asarray(w2) + np.asarray(a) * blip(law, w1)), dtype=float
    )


def draw(law: str, n: int, seed: int) -> pd.DataFrame:
    """One sample of ``n`` rows from the named law, with columns ``W1, W2, A, Y``."""
    rng = np.random.default_rng(seed)
    w1 = rng.uniform(-1.0, 1.0, n)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    a = rng.binomial(1, g0(w1, w2)).astype(float)
    y = rng.binomial(1, qbar0(a, w1, w2, law)).astype(float)
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Y": y})


# ------------------------------------------------------------------------- the learners


def outcome_learner() -> Pipeline:
    """The declared outcome learner: every pairwise product of ``(A, W1, W2)``, logistic."""
    return Pipeline(
        [
            ("features", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
            ("model", LogisticRegression(C=1e6, max_iter=5000, tol=1e-10)),
        ]
    )


def drop_w1_learner() -> Pipeline:
    """The ``targeting_necessity`` outcome learner, which keeps ``A`` and ``W2`` only.

    Columns 0 and 2 of the design ``(A, W1, W2)``.  Its limit blip is nonzero at both values
    of ``W2``, so its limit rule treats every unit and C3 holds.
    """
    return Pipeline(
        [
            ("keep", ColumnTransformer([("keep", "passthrough", [0, 2])])),
            ("features", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
            ("model", LogisticRegression(C=1e6, max_iter=5000, tol=1e-10)),
        ]
    )


def forest_learner() -> RandomForestClassifier:
    """The ``fold_locality`` outcome learner.  Its fixed ``random_state`` makes a refit exact."""
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=0)


def treatment_learner() -> LogisticRegression:
    """The declared treatment learner on ``(W1, W2)``, a correct parametric model."""
    return LogisticRegression(C=1e6, max_iter=1000)


# ------------------------------------------------------------------------------ the fit


class ValidationRowRule(TMLE):
    """The deliberate mutation of ``fold_locality``: learn each fold's rule on its own rows.

    Study-only.  The cross-fitted nuisances, the targeting and the variance are the fit's own.
    Only the rule changes: fold ``v``'s rule is learned on fold ``v``'s *validation* rows, the
    rows that then evaluate it.  The plug-in rule fits the outcome learner there.  A rule
    learner regresses (or classifies) the pseudo-outcome built from the fit's outer
    cross-fitted nuisances on those rows (:func:`validation_rule`).
    """

    def _regimes(self, data: Any, estimates: Any, **settings: Any) -> RegimeSet | None:
        assert self.learned_rule is not None
        covariates = np.asarray(data.covariates, dtype=float)
        treat = np.zeros(data.n, dtype=bool)
        for _, test in estimates.folds:
            rule = validation_rule(self, data, estimates, np.asarray(test))
            treat[test] = rule(covariates[test])
        values = np.zeros((data.n, 2, 1), dtype=float)
        values[:, 1, 0] = treat
        values[:, 0, 0] = ~treat
        return RegimeSet((self.learned_rule.name,), values, 0.0)


def validation_rule(
    estimator: TMLE, data: Any, nuisance: Any, test: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    """The rule of the ``fold_locality`` control, learned on one fold's validation rows.

    The plug-in rule is the blip sign of the outcome learner fitted on ``test``.  A rule
    learner is fitted on ``test`` to the pseudo-outcome of the fit's outer cross-fitted
    nuisances, truncated at the fit's ``g_bounds``.  Both read ``test``'s outcomes, which is
    the mutation.  A weighted classifier whose weighted rows on ``test`` carry one sign gives
    the constant rule of that sign, the package's convention, rather than a scikit-learn error.
    """
    rule = estimator.learned_rule
    assert rule is not None
    design = np.asarray(data.treatment_design(), dtype=float)
    outcome = np.asarray(data.outcome, dtype=float)
    weights = np.asarray(data.weights, dtype=float)
    if rule.loss == "plug_in":
        model = fit_on_rows(
            estimator.outcome_learner, design, outcome, weights, test, "classification", None
        )
        return lambda covariates: _blip(model, covariates) > 0.0
    target = pseudo_outcome(
        nuisance,
        nuisance.scaler.scale(outcome),
        np.asarray(data.treatment, dtype=float),
        estimator._rule_g_bounds(data),
    )[test]
    covariates = np.asarray(data.covariates, dtype=float)[test]
    if rule.loss == "ep":
        return validation_ep_rule(estimator, data, nuisance, test)
    if rule.loss == "blip":
        model = fit_learner(rule.learner, covariates, as_target(target, "regression"))
        return lambda rows: FoldRule("blip", model, False, 0, target).treat(rows)
    signs = (target > 0.0).astype(float)
    held = np.unique(signs[np.abs(target) > 0.0])
    if held.size < 2:
        # The package's one-class convention (``fit_fold_rule``): every row with weight carries
        # one label, so the rule is that label everywhere, and no classifier is fitted.
        constant = bool(held.size == 1 and held[0] > 0.5)
        return lambda rows: FoldRule("weighted_classification", None, constant, 0, target).treat(
            rows
        )
    labels = as_target(signs, "classification")
    model = fit_learner(rule.learner, covariates, labels, np.abs(target))
    return lambda rows: FoldRule("weighted_classification", model, False, 0, target).treat(rows)


def validation_ep_rule(
    estimator: TMLE, data: Any, nuisance: Any, test: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    """The ``fold_locality`` control's EP rule, fitted on one fold's validation rows.

    The EP curve at the largest member of the rule's sieve is fitted on ``test`` from the
    fit's outer cross-fitted nuisances there, with no inner refit and no size selection, so
    the rows that evaluate the rule also chose it.  The fit reads ``test``'s outcomes, which
    is the mutation.
    """
    curve = outer_ep_curve(estimator, data, nuisance, test)
    return lambda covariates: curve(covariates) > 0.0


def outer_ep_curve(
    estimator: TMLE, data: Any, nuisance: Any, rows: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    """The EP curve fitted on ``rows`` from the fit's outer cross-fitted nuisances there.

    The curve is the largest member of the rule's sieve, or its declared size, with no inner
    refit.  It returns the curve's value at covariate rows in the fit's layout.  Fitted on a
    fold's validation rows it is the ``fold_locality`` control; fitted on ``T_v`` it is the
    unit witness W-c2's mutation, whose nuisances at ``T_v`` were trained on fold ``v``.
    """
    test = rows
    from dataclasses import fields, replace

    from cleverly.bases import Sieve
    from cleverly.effect_modification import ModifierReader, modifier_frame
    from cleverly.estimators.ep import curve_from_pieces, nuisance_pieces, sieve_member
    from cleverly.learners._fitting import seed_unset

    rule = estimator.learned_rule
    assert rule is not None and rule.modifiers is not None
    modifiers = rule.modifiers
    sieve = rule.sieve if rule.sieve is not None else Sieve.default(modifiers)
    family = sieve.basis
    size = int(family.max_size) if sieve.chosen_by_cv else int(sieve.size_at(data.n))
    control, treated = nuisance.outcome.levels
    whole = nuisance_pieces(
        data,
        nuisance,
        pair=(float(treated), float(control)),
        g_bounds=estimator._rule_g_bounds(data),
        alpha=estimator.alpha,
    )
    pieces = replace(
        whole,
        **{
            item.name: np.asarray(getattr(whole, item.name))[test]
            for item in fields(whole)
            if item.name != "pair"
        },
    )
    basis = sieve_member(family, size, modifiers)
    values = modifier_frame(data.subset(np.asarray(test)), tuple(modifiers.columns))
    width = float(np.diff(nuisance.scaler.unscale_levels(np.array([0.0, 1.0])))[0])
    curve, _ = curve_from_pieces(
        pieces,
        np.asarray(basis.evaluate(values, modifiers), dtype=float),
        basis=basis,
        modifiers=modifiers,
        scale="difference",
        width=width,
        clip=True,
        final_learner=seed_unset(rule.learner, estimator.random_state),
        values=values,
    )
    reader = ModifierReader.of(data, tuple(modifiers.columns))
    return lambda covariates: np.asarray(curve.predict(reader(covariates)), dtype=float)


def estimator(
    learner: Any, fold_seed: int, *, mutation: bool = False, rule: LearnedRule | None = None
) -> TMLE:
    """The declared estimator, with the fold seed of rule L2.

    ``rule`` is the declared rule, the plug-in ``LearnedRule()`` by default.
    """
    kind = ValidationRowRule if mutation else TMLE
    return kind(
        learned_rule=LearnedRule() if rule is None else rule,
        n_folds=N_FOLDS,
        cv_evaluation=True,
        targeting_scheme="pooled",
        g_bounds="auto",
        outcome_learner=learner,
        treatment_learner=treatment_learner(),
        random_state=fold_seed,
    )


@contextlib.contextmanager
def solver_warning_count() -> Iterator[list[int]]:
    """Count the solver warnings raised inside the block, in ``counter[0]``.

    Every warning is recorded, so a warning that a filter elsewhere would show once is
    counted each time it fires.  The other warnings are re-emitted unchanged.
    """
    counter = [0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield counter
    for message in caught:
        if issubclass(message.category, SOLVER_WARNINGS):
            counter[0] += 1
        else:
            warnings.warn_explicit(
                message.message, message.category, message.filename, message.lineno
            )


def fit(
    frame: pd.DataFrame,
    learner: Any,
    fold_seed: int,
    *,
    mutation: bool = False,
    rule: LearnedRule | None = None,
) -> Any:
    """Fit the declared estimator to one sample and return the single result."""
    return (
        estimator(learner, fold_seed, mutation=mutation, rule=rule)
        .fit(frame, outcome="Y", treatment="A", covariates=list(COVARIATES))
        .single()
    )


def untargeted_estimate(result: Any) -> float:
    """The same fit without its fluctuation: the fold average of the initial plug-ins.

    Each fold's plug-in is the mean of ``Qbar_v(d_i, W_i)`` over its validation rows, read off
    the out-of-fold outcome regression at the fit's own rule, and the folds are averaged with
    the weight ``1/V`` that the fit uses.
    """
    nuisance = result.nuisance
    control, treated = nuisance.outcome.levels
    scaler = nuisance.scaler
    q0 = np.asarray(scaler.unscale_levels(nuisance.outcome.arms[control]), dtype=float)
    q1 = np.asarray(scaler.unscale_levels(nuisance.outcome.arms[treated]), dtype=float)
    treat = rule_of(result)
    plug_in = np.where(treat, q1, q0)
    value = float(np.mean([np.mean(plug_in[test]) for _, test in nuisance.folds]))
    if not np.isfinite(value):
        raise RuntimeError(f"a non-finite untargeted estimate (rule L4): {value}")
    return value


def rule_of(result: Any) -> np.ndarray:
    """The rule the fit used at every row: ``True`` where it assigns the higher arm code."""
    return np.asarray(result.nuisance.regimes.values[:, 1, 0], dtype=float) > 0.5


# -------------------------------------------------------------------------- the harness


class HarnessMismatch(RuntimeError):
    """A truth refit whose rule differs from the fit's rule on a validation row (rule L4)."""


@dataclass(frozen=True)
class Truth:
    """What the harness computes for one fit.

    Parameters
    ----------
    truth : float
        ``(1/V) sum_v Psi_{d_v}(P0)``, the value of the rules the fit used.
    oracle_se : float
        ``sqrt(V^-2 sum_v Var_P0 D*(d_v, Qbar0, g0) / n_v)``, by the same quadrature.
    fold_values : tuple of float
        ``Psi_{d_v}(P0)`` for each fold.
    rows_checked : int
        The validation rows whose refit rule equals the fit's rule.
    """

    truth: float
    oracle_se: float
    fold_values: tuple[float, ...]
    rows_checked: int


def _blip(model: Any, covariates: np.ndarray) -> np.ndarray:
    """``Qbar(1, W) - Qbar(0, W)`` of a fitted outcome learner at the rows of ``covariates``.

    The design is ``(A, W1, W2)``, as the package builds it, and the prediction is the
    package's own ``predict_mean`` clipped to the unit interval, as the fit's is.
    """
    ones = np.ones((covariates.shape[0], 1))
    treated = np.clip(predict_mean(model, np.hstack([ones, covariates]), "classification"), 0, 1)
    control = np.clip(
        predict_mean(model, np.hstack([0.0 * ones, covariates]), "classification"), 0, 1
    )
    return np.asarray(treated - control, dtype=float)


def rule_value(treat: Mapping[float, np.ndarray], law: str) -> tuple[float, float]:
    """``Psi_d(P0)`` and ``Var_P0 D*(d, Qbar0, g0)`` of a rule given on the grid.

    ``treat[w2]`` is the rule at each grid point of ``W1`` for that ``W2``.  Both integrals
    use the trapezoid rule on :data:`GRID`, with the density ``1/2`` of ``W1`` and the
    probability ``1/2`` of each ``W2``.  With ``Q = Qbar0(d(W), W)`` and ``g = g0(d(W) | W)``,
    the variance is ``E[Q (1 - Q) / g] + E[Q^2] - Psi^2``.
    """
    value = 0.0
    second = 0.0
    for w2 in W2_LEVELS:
        rule = np.asarray(treat[w2], dtype=float)
        q = qbar0(rule, GRID, w2, law)
        treated = g0(GRID, w2)
        g = np.where(rule > 0.5, treated, 1.0 - treated)
        value += 0.5 * np.trapezoid(q, GRID) / 2.0
        second += 0.5 * np.trapezoid(q * (1.0 - q) / g + q**2, GRID) / 2.0
    return float(value), float(second - value**2)


def fixed_rule_grid(rule: Callable[[np.ndarray, float], np.ndarray]) -> dict[float, np.ndarray]:
    """A known rule ``rule(w1, w2)`` on the grid, as :func:`rule_value` reads it."""
    return {w2: np.asarray(rule(GRID, w2), dtype=bool) for w2 in W2_LEVELS}


def fold_rule(
    result: Any,
    learner: Any,
    fold: int,
    *,
    source: Literal["training", "validation"] = "training",
) -> Callable[[np.ndarray], np.ndarray]:
    """Refit fold ``fold``'s rule of ``result`` and return it as a function of the covariates.

    ``source`` names the rows the fit learned the rule on.  An in-sample fit's one
    pseudo-fold learned its rule on every row, so its training rows are all rows.  The plug-in rule refits
    ``learner``, the fit's outcome learner, through the package's own ``fit_on_rows`` with the
    fit's own weights.  A rule learner on the training rows refits through the package's
    ``fit_fold_rule`` with the fold's recorded inner seed; on the validation rows it refits
    :func:`validation_rule`.  That refit reproduces the fit from its record through the
    package's own code, so it checks reproducibility, not the construction, which the unit
    witnesses W-g2 and W-g4 check.  The comparison of the recorded inner seed with
    ``inner_seed(split_seed, fold)`` is a record-integrity guard: the fit derives both from
    the same call, so it fails only on a corrupted or hand-edited record.
    """
    data = result.data
    nuisance = result.nuisance
    train, test = list(nuisance.folds)[fold]
    if getattr(nuisance.folds, "is_single", False):
        # An in-sample fit (cross_fit=False) has one pseudo-fold with an empty training
        # set, and it learns its one rule on every row. A cross-fitted fit never reaches this.
        train = np.arange(data.n)
    rule = getattr(getattr(result, "estimator", None), "learned_rule", None) or LearnedRule()
    if source == "validation":
        if rule.loss == "plug_in":
            design = np.asarray(data.treatment_design(), dtype=float)
            model = fit_on_rows(
                learner,
                design,
                np.asarray(data.outcome, dtype=float),
                np.asarray(data.weights, dtype=float),
                np.asarray(test),
                "classification",
                None,
            )
            return lambda covariates: _blip(model, covariates) > 0.0
        return validation_rule(result.estimator, data, nuisance, np.asarray(test))
    if rule.loss == "plug_in":
        model = fit_on_rows(
            learner,
            np.asarray(data.treatment_design(), dtype=float),
            np.asarray(data.outcome, dtype=float),
            np.asarray(data.weights, dtype=float),
            np.asarray(train),
            "classification",
            None,
        )
        return lambda covariates: _blip(model, covariates) > 0.0
    split_seed, inner_seeds = split_seeds(result)
    seed = inner_seeds[fold]
    if seed != inner_seed(split_seed, fold):
        raise HarnessMismatch(f"fold {fold}: the recorded inner seed is not the split's")
    fitted = fit_fold_rule(
        data,
        np.asarray(train),
        loss=rule.loss,
        learner=rule.learner,
        fit_inner=partial(result.estimator._inner_rule_nuisances, scaler=nuisance.scaler),
        scaler=nuisance.scaler,
        g_bounds=result.config.g_bounds,
        seed=seed,
        modifiers=rule.modifiers,
        sieve=rule.sieve,
        alpha=result.estimator.alpha,
    )
    return fitted.treat


def split_seeds(result: Any) -> tuple[int, tuple[int, ...]]:
    """The split seed and the recorded inner seeds of a fit of one split, or of a split view.

    A fit of one split reads ``result.repeats[0].seed`` and its record.  A view of one split
    of a fit of several (``tests.studies._learned_rule_split_mean_law.split_view``) carries
    ``seed`` and ``inner_seeds`` itself.
    """
    if hasattr(result, "extra"):
        (split,) = result.extra["learned_rule"].splits
        return int(result.repeats[0].seed), split.inner_seeds
    return int(result.seed), tuple(result.inner_seeds)


def harness(
    result: Any,
    learner: Any,
    law: str,
    *,
    source: Literal["training", "validation"] = "training",
) -> Truth:
    """Refit each fold's rule, check it against the fit's rule, and integrate its value.

    ``source`` names the rows the fit learned each fold's rule on: the training complement for
    the declared estimator, and the validation rows for the ``fold_locality`` control.  The
    refit is :func:`fold_rule`, so a deterministic learner reproduces the fitted rule exactly.

    Raises
    ------
    HarnessMismatch
        When the refit rule differs from the fit's rule on any validation row.
    """
    covariates = np.asarray(result.data.covariates, dtype=float)
    fitted = rule_of(result)
    grid = {w2: np.column_stack([GRID, np.full_like(GRID, w2)]) for w2 in W2_LEVELS}
    values: list[float] = []
    variances: list[float] = []
    sizes: list[int] = []
    checked = 0
    for fold, (_, test) in enumerate(result.nuisance.folds):
        rule = fold_rule(result, learner, fold, source=source)
        refit = rule(covariates[test])
        disagree = int(np.sum(refit != fitted[test]))
        if disagree:
            raise HarnessMismatch(
                f"fold {fold}: the refit rule differs from the fit's rule on {disagree} of "
                f"{len(test)} validation rows"
            )
        checked += len(test)
        value, variance = rule_value({w2: rule(points) for w2, points in grid.items()}, law)
        values.append(value)
        variances.append(variance)
        sizes.append(len(test))
    folds = len(values)
    oracle = float(np.sqrt(sum(v / m for v, m in zip(variances, sizes, strict=True))) / folds)
    return Truth(
        truth=float(np.mean(values)),
        oracle_se=oracle,
        fold_values=tuple(values),
        rows_checked=checked,
    )


CONSTANT_LEVELS = (CONSTANT_NODE_STATUS, CONSTANT_ARM_CELL_STATUS)


def interval(estimate: Any) -> tuple[float, float, float]:
    """Read a learned value without assigning coverage to its diagnostic interval."""
    if estimate.inference in CONSTANT_LEVELS:
        se = float(estimate.plugin_std_error)
        limits = (np.nan, np.nan)
    else:
        se = float(estimate.std_error)
        limits = estimate.ci
        if not np.isfinite(limits).all():
            raise RuntimeError("non-finite learned-rule limits (rule L4)")
    if not np.isfinite([estimate.psi, se]).all():
        raise RuntimeError("a non-finite estimate or standard error (rule L4)")
    return se, *limits


def value_row(
    *, estimate: Any, alpha: float, property_name: str, requested: int, **fields: Any
) -> dict[str, Any]:
    """Property row for a learned value, including a miss when inference is withheld."""
    se, low, high = interval(estimate)
    held = estimate.inference in CONSTANT_LEVELS
    rejected = 0
    if not held:
        p = estimate.pvalue
        if not np.isfinite(p):
            raise RuntimeError("non-finite learned-rule p-value (rule L4)")
        rejected = int(p < alpha)
    return {
        **fields,
        "property": property_name,
        "requested_replicates": requested,
        "failed_replicates": 0,
        "estimate": float(estimate.psi),
        "std_error": se,
        "covered": int(low <= fields["truth"] <= high),
        "rejected": rejected,
        "withheld": int(held),
    }


def count_withheld(summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Leave previously recorded summaries intact when the draw record had no flag."""
    if "withheld" in rows:
        counts = rows.groupby(["property", "cell"])["withheld"].sum()
        summary["withheld_replicates"] = counts.reindex(
            pd.MultiIndex.from_frame(summary[["property", "cell"]])
        ).to_numpy(dtype=int)


def measured(
    frame: pd.DataFrame,
    learner: Any,
    law: str,
    fold_seed: int,
    *,
    mutation: bool = False,
    rule: LearnedRule | None = None,
) -> tuple[Any, Truth, int]:
    """Fit one sample, run its harness, and count the solver warnings of both.

    Rule L4 stops the run on a non-finite estimate or standard error and on a harness mismatch.
    Each of those raises a ``RuntimeError`` here, which the primary phase does not record, so
    the run stops.  RM39b supersedes L4 for a recordable fitting error from ``cleverly`` or a
    numerical library: the primary phase records it as one lost replication, which the failure
    bound counts, and never replaces the replication.
    """
    with solver_warning_count() as count:
        result = fit(frame, learner, fold_seed, mutation=mutation, rule=rule)
        truth = harness(result, learner, law, source="validation" if mutation else "training")
    estimate = result.estimates[ESTIMAND]
    if not (np.isfinite(estimate.psi) and np.isfinite(estimate.std_error)):
        raise RuntimeError(f"a non-finite estimate or standard error (rule L4): {estimate}")
    return result, truth, count[0]


# ------------------------------------------------------------------ the primary rows


def primary_sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    """The sample of primary replication ``key``, drawn from the sample seed of ``record``."""
    scenario, replicate, n = key
    sample_seed = replicate_seed(record, scenario, replicate)
    return draw(scenario, n, sample_seed)


def primary_row(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> dict[str, Any]:
    """One primary replication: the fold seed of ``record``, the fit of ``frame``, its truth."""
    scenario, replicate, n = key
    fold_seed = stream_seed(record, "fold_partition", "primary", scenario, replicate)
    result, truth, solver_warnings = measured(frame, outcome_learner(), scenario, fold_seed)
    estimate = result.estimates[ESTIMAND]
    std_error, low, high = reported_inference(estimate)
    return {
        "implementation": record.implementation,
        "scenario": scenario,
        "replicate": replicate,
        "n": n,
        "estimand": ESTIMAND,
        "truth": truth.truth,
        "estimate": float(estimate.psi),
        "inference_estimate": float(estimate.psi),
        "std_error": std_error,
        "ci_lower": low,
        "ci_upper": high,
        "inference_scale": "identity",
        "covered": int(low <= truth.truth <= high),
        "initial_estimate": untargeted_estimate(result),
        "oracle_se": truth.oracle_se,
        "rule_rows_checked": truth.rows_checked,
        "solver_warnings": solver_warnings,
    }


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    return [primary_row(record, key, frame)]


def draw_and_fit(
    record: StudyRecord, *, replicates: int, n: int, n_jobs: int
) -> replication.PhaseResult:
    """Every primary replication of ``record``, with the harness columns after the schema."""
    outcomes = replication.fit_primary(
        [
            (scenario, replicate, n)
            for scenario in record.scenarios
            for replicate in range(replicates)
        ],
        partial(_primary, record),
        draw=partial(primary_sample, record),
        rows_at=None,
        n_jobs=n_jobs,
        implementation=record.implementation,
        seed_of=lambda key: replicate_seed(record, key[0], key[1]),
    )
    rows = pd.DataFrame([row for fitted in outcomes.kept for row in fitted])
    return replication.result(outcomes, rows.loc[:, [*REPLICATE_COLUMNS, *HARNESS_COLUMNS]])


def harness_artifact(rows: pd.DataFrame) -> pd.DataFrame:
    """The harness columns of the primary rows, keyed by scenario and replication."""
    return rows.loc[:, ["scenario", "replicate", "truth", *HARNESS_COLUMNS]].sort_values(
        ["scenario", "replicate"], ignore_index=True
    )


# -------------------------------------------------------------------------- the seeds


@dataclass(frozen=True)
class PropertyDraw:
    """One property cell's draw label, before rule L3 resolves it."""

    family: str
    label: str
    replicates: int
    law: str


def seed_labels(
    record: StudyRecord,
    primary_replicates: int,
    draws: tuple[PropertyDraw, ...],
) -> dict[tuple[str, str], tuple[Any, ...]]:
    """Apply rule L3 and return the suffix each property draw label resolves to.

    A sample seed is judged against every sample seed of the same law on the same record: the
    primary scenarios first, then the property cells in declaration order, then the replicates
    of a cell by index.  A colliding property cell moves its whole label to the same label
    followed by ``"retry"`` and the smallest counter ``j >= 1`` that leaves the set.  A
    collision inside a primary scenario stops the declaration.

    Returns
    -------
    dict
        ``(family, label) -> ()`` for a cell that keeps its label, and ``("retry", j)`` for one
        that moved.
    """
    taken: dict[str, set[int]] = {}
    for scenario in record.scenarios:
        seen = taken.setdefault(scenario, set())
        seeds = [replicate_seed(record, scenario, r) for r in range(primary_replicates)]
        if len(set(seeds)) != len(seeds) or set(seeds) & seen:
            raise RuntimeError(f"{record.slug}: primary seeds of {scenario} collide (rule L3)")
        seen.update(seeds)
    out: dict[tuple[str, str], tuple[Any, ...]] = {}
    for spec in draws:
        seen = taken.setdefault(spec.law, set())
        counter = 0
        while True:
            suffix: tuple[Any, ...] = () if counter == 0 else ("retry", counter)
            seeds = [
                stream_seed(record, "property_sample", spec.family, spec.label, r, *suffix)
                for r in range(spec.replicates)
            ]
            if len(set(seeds)) == len(seeds) and not set(seeds) & seen:
                break
            counter += 1
        seen.update(seeds)
        out[spec.family, spec.label] = suffix
    return out


def declared_sample_seeds(
    record: StudyRecord,
    primary_replicates: int,
    draws: tuple[PropertyDraw, ...],
    suffixes: Mapping[tuple[str, str], tuple[Any, ...]],
) -> set[int]:
    """Every sample seed a declared run of ``record`` draws, primary and property."""
    seeds = {
        replicate_seed(record, scenario, r)
        for scenario in record.scenarios
        for r in range(primary_replicates)
    }
    for spec in draws:
        suffix = suffixes[spec.family, spec.label]
        seeds.update(
            stream_seed(record, "property_sample", spec.family, spec.label, r, *suffix)
            for r in range(spec.replicates)
        )
    return seeds


def smoke_record(record: StudyRecord) -> StudyRecord:
    """The throwaway record of a smoke run (rule L9)."""
    from dataclasses import replace

    return replace(
        record,
        seed=stream_seed(record, "rm30", "smoke"),
        resampling_seed=stream_seed(record, "rm30", "smoke-resampling"),
    )
