r"""The laws, the fits and the truths of the ``learned-rule-fold-covariance`` study.

The reported variance of a cross-fitted learned-rule value is the variance of its influence curve
plus an estimate of the covariance between folds, :math:`\max(0, C)` with
:math:`C = \sum_{u \ne v} \omega_v \omega_u T_{vu} T_{uv}`
(:mod:`cleverly.inference.fold_covariance`). The second part matters where the fold rules have not
settled: with no treatment effect, a weak one or a constant one, each fold learns another rule.
This module draws those laws, fits every composition whose interval carries the term, and computes
each fit's own target.

Every law keeps the covariates, the treatment mechanism and the outcome base of
:mod:`tests.studies._learned_rule_law`, ``logit Qbar0(a, W) = 0.2 + 0.5 W1 - 0.3 W2 + a b(W)``, and
differs in the blip ``b`` (:data:`BLIPS`). A cell with more covariates adds independent standard
normal ones, which enter neither the outcome nor the treatment.

The target is data-adaptive: the fold average of the values of the rules the fit learned. The
harness refits each rule through the package's ``fit_on_rows`` or ``fit_fold_rule``, requires the
fit's own rule on every validation row (rule L4), and integrates its value on the 4,001 points of
``W1`` for each ``W2``. Two shortcuts are exact:

- where ``b = 0``, every rule has the value :math:`E \bar Q_0(0, W)`, whatever its covariates;
- a rule from a logistic model with treatment-by-covariate terms is the sign of a linear function,
  so given ``(W1, W2)`` the normal covariates treat with a normal probability.

:func:`readings` returns one :class:`Reading` per reported parameter: the package's estimate and
interval, and beside them the standard error of the curve alone and the one with
:math:`\sum_{u \ne v} (\omega_v T_{vu})^2` in place of :math:`C`, the study's two controls.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from cleverly._inference_status import SEPARATED_SCORE_STATUS
from cleverly.estimators import TMLE
from cleverly.estimators._nuisance import fit_on_rows
from cleverly.interventions import LearnedRule, Static
from cleverly.interventions.learned import fold_rules
from cleverly.learners._fitting import predict_mean
from tests.studies import _learned_rule_compositions_law as compositions
from tests.studies import _learned_rule_ep_law as ep_law
from tests.studies import _learned_rule_intermediate_law as intermediate_law
from tests.studies import _learned_rule_law as base
from tests.studies import _learned_rule_learners_law as learners_law
from tests.studies import _learned_rule_optimal_law as optimal_law
from tests.studies import _learned_rule_split_mean_law as split_mean_law
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence.inference import Interval, binary_pairs, clopper_pearson
from tests.studies.evidence.properties import spread_values
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.schema import STUDY_WITHHELD, reported_inference

#: The blip ``b(W)`` of each law on the logit scale, as a function of ``W1``.
BLIPS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "non_exceptional": base.BLIPS["non_exceptional"],
    "exceptional": base.BLIPS["exceptional"],
    "weak_blip": base.BLIPS["weak_blip"],
    "constant_05": lambda w1: 0.05 + 0.0 * w1,
    "weaker_blip": lambda w1: 0.05 * w1,
    "constant_10": lambda w1: 0.10 + 0.0 * w1,
    "constant_15": lambda w1: 0.15 + 0.0 * w1,
    "constant_20": lambda w1: 0.20 + 0.0 * w1,
    "partially_exceptional": optimal_law.BLIPS["partially_exceptional"],
}

#: The two levels of the ``levels`` composition's intermediate, and its main effect on the logit
#: scale. Its treatment effect is 0 at both levels.
LEVELS = (0.0, 1.0)
Z_MAIN = intermediate_law.Z_MAIN

#: A copied contrast is 0 in every row and its interval is ``[0, 0]``. Its coverage reads the
#: target against this distance, and its row records :data:`COPIED_SE`, because the row rules
#: refuse a standard error of 0.
COPIED_TOLERANCE = 1e-9
COPIED_SE = 1e-12

VALUE = "ey_learned_rule[learned rule]"
KNOWN = {"none": "ey_known_regime[always 0]", "all": "ey_known_regime[always 1]"}
CONTRASTS = {
    "none": "ate_learned_rule[learned rule vs always 0]",
    "all": "ate_learned_rule[learned rule vs always 1]",
}


# ------------------------------------------------------------------------- the learners


def treatment_products(design: np.ndarray) -> np.ndarray:
    """``(A, W, A W)`` of the package's design ``(A, W)``: a blip linear in every covariate."""
    design = np.asarray(design, dtype=float)
    return np.column_stack([design, design[:, :1] * design[:, 1:]])


def _logistic() -> LogisticRegression:
    return LogisticRegression(C=1e6, max_iter=5000, tol=1e-10)


def treatment_products_learner() -> Pipeline:
    """A logistic model with a main term of every column and every treatment-by-covariate term."""
    return Pipeline([("features", FunctionTransformer(treatment_products)), ("model", _logistic())])


def ridge_learner() -> Pipeline:
    """:func:`treatment_products_learner` with a ridge penalty of 20, which shrinks the effects."""
    return Pipeline(
        [
            ("features", FunctionTransformer(treatment_products)),
            ("model", LogisticRegression(C=1.0 / 20.0, max_iter=5000, tol=1e-10)),
        ]
    )


def main_terms_learner() -> LogisticRegression:
    """A logistic model with main terms alone, so each fold treats everybody or nobody."""
    return _logistic()


class SelectedByBIC(ClassifierMixin, BaseEstimator):
    """The logistic model that BIC picks among no, a constant and a varying treatment effect."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> SelectedByBIC:
        """Fit the three nested models and keep the one with the smallest BIC."""
        products = treatment_products(np.asarray(X, dtype=float))
        width = np.asarray(X).shape[1]
        weights = np.ones(len(products)) if sample_weight is None else np.asarray(sample_weight)
        columns = [list(range(1, width)), list(range(width)), list(range(products.shape[1]))]
        best = np.inf
        for chosen in columns:
            model = _logistic().fit(products[:, chosen], y, sample_weight=weights)
            log_likelihood = np.sum(
                weights
                * np.log(model.predict_proba(products[:, chosen]))[
                    np.arange(len(products)), np.searchsorted(model.classes_, y)
                ]
            )
            score = np.log(len(products)) * (len(chosen) + 1) - 2.0 * log_likelihood
            if score < best:
                best, self.columns_, self.model_ = score, chosen, model
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """The selected model's class probabilities."""
        return self.model_.predict_proba(
            treatment_products(np.asarray(X, dtype=float))[:, self.columns_]
        )

    def predict(self, X: Any) -> np.ndarray:
        """The selected model's likeliest class."""
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def boosting_learner() -> HistGradientBoostingClassifier:
    """The boosted trees of the reported ``no_effect_boosting`` cell."""
    return HistGradientBoostingClassifier(
        max_iter=60, max_depth=3, learning_rate=0.08, early_stopping=False, random_state=0
    )


OUTCOME_LEARNERS: dict[str, Callable[[], Any]] = {
    "all_products": base.outcome_learner,
    "treatment_products": treatment_products_learner,
    "ridge": ridge_learner,
    "main_terms": main_terms_learner,
    "bic": SelectedByBIC,
    "hinge": optimal_law.hinge_learner,
    "boosting": boosting_learner,
}

RULES: dict[str, Callable[[], LearnedRule]] = {
    "plug_in": LearnedRule,
    "blip": lambda: learners_law.rule("blip"),
    "weighted_classification": lambda: learners_law.rule("weighted_classification"),
    "ep": ep_law.rule,
}


# ---------------------------------------------------------------------------- the cells


@dataclass(frozen=True)
class Cell:
    """One fitted setting of the study: a law, a size and a composition.

    Parameters
    ----------
    law : str
        A name of :data:`BLIPS`.
    n : int, default 2000
        The rows of a draw.
    folds : int, default 10
        The outer folds.
    covariates : int, default 2
        The adjustment columns.
    learner : str, default "all_products"
        A name of :data:`OUTCOME_LEARNERS`.
    rule : str, default "plug_in"
        A name of :data:`RULES`.
    composition : str or None, default None
        ``weights``, ``strata``, ``levels``, ``clusters``, ``fold_targeting``, ``stacked``,
        ``estimated_mechanism`` or ``splits``.
    clusters : int, default 0
        The clusters of a clustered draw.
    regimes : bool, default True
        Whether the fit also reports the contrasts with treating nobody and everybody.
    """

    law: str
    n: int = 2_000
    folds: int = 10
    covariates: int = 2
    learner: str = "all_products"
    rule: str = "plug_in"
    composition: str | None = None
    clusters: int = 0
    regimes: bool = True


#: Every fitted setting. ``clusters_30`` has 1,020 rows, 34 to a cluster as in
#: ``learned-rule-compositions``, because 2,000 rows do not fill 30 equal clusters.
CELLS: dict[str, Cell] = {
    "settled": Cell("non_exceptional"),
    "settled_20_covariates": Cell("non_exceptional", covariates=20, learner="treatment_products"),
    "no_effect": Cell("exceptional"),
    "weak_effect": Cell("weak_blip"),
    "constant_effect": Cell("constant_05"),
    "no_effect_5_folds": Cell("exceptional", folds=5),
    "no_effect_500_rows": Cell("exceptional", n=500),
    "blip_learner": Cell("exceptional", rule="blip", regimes=False),
    "classification_learner": Cell("exceptional", rule="weighted_classification", regimes=False),
    "ep_learner": Cell("exceptional", rule="ep", regimes=False),
    "weights": Cell("exceptional", composition="weights"),
    "strata": Cell("exceptional", composition="strata"),
    "levels": Cell("exceptional", composition="levels"),
    "clusters_200": Cell("exceptional", composition="clusters", clusters=200),
    "fold_targeting": Cell("exceptional", composition="fold_targeting"),
    "stacked": Cell("exceptional", composition="stacked"),
    "estimated_mechanism": Cell("exceptional", composition="estimated_mechanism"),
    "five_splits": Cell("exceptional", composition="splits"),
    "clusters_30": Cell("exceptional", n=1_020, composition="clusters", clusters=30, regimes=False),
    "bic_10_folds": Cell("constant_20", learner="bic"),
    "bic_5_folds": Cell("constant_20", folds=5, learner="bic"),
    "boosting": Cell(
        "exceptional", n=1_000, folds=5, covariates=4, learner="boosting", regimes=False
    ),
    "main_terms_05_10_folds": Cell("constant_05", learner="main_terms"),
    "main_terms_10_10_folds": Cell("constant_10", learner="main_terms"),
    "main_terms_05_5_folds": Cell("constant_05", folds=5, learner="main_terms"),
    "main_terms_10_5_folds": Cell("constant_10", folds=5, learner="main_terms"),
    "no_effect_for_most": Cell("partially_exceptional", learner="hinge"),
}


def tags(cell: Cell) -> dict[str, str]:
    """The reading of each reported parameter of one result, and its name in the estimates.

    The readings of the ``levels`` composition are these at each level, with ``_z0`` or ``_z1``
    after them (:func:`reading_tags`).
    """
    names = {"value": VALUE} | (CONTRASTS if cell.regimes else {})
    if cell.composition != "strata":
        return names
    return names | {
        f"{tag}_w2_{int(w2)}": f"{name}[W2={w2}]"
        for tag, name in names.items()
        for w2 in base.W2_LEVELS
    }


def reading_tags(cell: Cell) -> tuple[str, ...]:
    """Every reading of one fit of ``cell``, in the order :func:`readings` returns them."""
    if cell.composition == "levels":
        return tuple(f"{tag}_z{int(z)}" for z in LEVELS for tag in tags(cell))
    return tuple(tags(cell))


# --------------------------------------------------------------------------- the law


def _linear_predictor(cell: Cell, a: Any, w1: np.ndarray, w2: Any, z: Any = 0.0) -> np.ndarray:
    w1 = np.asarray(w1, dtype=float)
    return np.asarray(
        0.2
        + 0.5 * w1
        - 0.3 * np.asarray(w2)
        + np.asarray(a) * BLIPS[cell.law](w1)
        + Z_MAIN * np.asarray(z),
        dtype=float,
    )


def qbar0(cell: Cell, a: Any, w1: np.ndarray, w2: Any, z: Any = 0.0) -> np.ndarray:
    """``P(Y = 1 | A = a, W)``, at level ``z`` of an intermediate, marginal over a cluster effect."""
    eta = _linear_predictor(cell, a, w1, w2, z)
    if cell.composition != "clusters":
        return np.asarray(expit(eta), dtype=float)
    nodes, masses = np.polynomial.hermite_e.hermegauss(compositions.HERMITE_NODES)
    conditional = expit(eta[..., None] + compositions.SIGMA_U * nodes)
    return np.asarray(conditional @ (masses / masses.sum()), dtype=float)


def draw(cell: Cell, seed: int) -> pd.DataFrame:
    """One sample of ``cell``, drawn in the order ``W1, W2, X, A``, ``Z`` or the effect, ``Y``."""
    rng = np.random.default_rng(seed)
    n = cell.n
    w1 = rng.uniform(-1.0, 1.0, n)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    noise = rng.normal(size=(n, cell.covariates - 2))
    a = rng.binomial(1, base.g0(w1, w2)).astype(float)
    frame = pd.DataFrame({"W1": w1, "W2": w2})
    for column in range(noise.shape[1]):
        frame[f"X{column + 1}"] = noise[:, column]
    frame["A"] = a
    eta = _linear_predictor(cell, a, w1, w2)
    if cell.composition == "levels":
        frame["Z"] = rng.binomial(1, intermediate_law.q0(1.0, a, w1)).astype(float)
        eta = eta + Z_MAIN * frame["Z"].to_numpy()
    if cell.composition == "clusters":
        if n % cell.clusters:
            raise ValueError(f"{n} rows do not fill {cell.clusters} equal clusters")
        frame["cluster"] = np.repeat(np.arange(cell.clusters), n // cell.clusters)
        effect = rng.normal(0.0, compositions.SIGMA_U, cell.clusters)
        eta = eta + effect[frame["cluster"].to_numpy()]
    if cell.composition == "weights":
        frame["w"] = compositions.weight(w1)
    frame["Y"] = rng.binomial(1, expit(eta)).astype(float)
    return frame


# ------------------------------------------------------------------------------ the fit


def covariate_names(cell: Cell) -> list[str]:
    """The adjustment columns of ``cell``, in the order of the outcome design."""
    return ["W1", "W2", *(f"X{column + 1}" for column in range(cell.covariates - 2))]


def estimator(cell: Cell, fold_seed: int) -> TMLE:
    """The declared estimator of ``cell``, with the fold seed of rule L2."""
    return TMLE(
        learned_rule=RULES[cell.rule](),
        interventions=[Static(1), Static(0)] if cell.regimes else None,
        n_folds=cell.folds,
        cv_evaluation=cell.composition != "stacked",
        targeting_scheme="fold" if cell.composition == "fold_targeting" else "pooled",
        g_bounds="auto",
        repeats=split_mean_law.SPLITS if cell.composition == "splits" else 1,
        outcome_learner=OUTCOME_LEARNERS[cell.learner](),
        treatment_learner=base.treatment_learner(),
        intermediate_learner=(
            intermediate_law.intermediate_learner() if cell.composition == "levels" else None
        ),
        random_state=fold_seed,
    )


def fit(cell: Cell, frame: pd.DataFrame, fold_seed: int) -> Mapping[float, Any]:
    """Fit ``cell`` to one sample: the result of each level, or one result under the key 0."""
    arguments: dict[str, Any] = {}
    if cell.composition != "estimated_mechanism":
        arguments["treatment_probabilities"] = optimal_law.known_probabilities(frame)
    if cell.composition == "weights":
        # The weight depends on W1 alone, so the weighted population keeps the mechanism.
        arguments |= {"weights": "w", "mechanism_law": "target"}
    elif cell.composition == "strata":
        arguments["strata"] = ["W2"]
    elif cell.composition == "levels":
        arguments["intermediate"] = "Z"
    elif cell.composition == "clusters":
        arguments["id"] = "cluster"
    fitted = estimator(cell, fold_seed).fit(
        frame, outcome="Y", treatment="A", covariates=covariate_names(cell), **arguments
    )
    if cell.composition == "levels":
        return {z: fitted[z] for z in LEVELS}
    return {0.0: fitted.single()}


# -------------------------------------------------------------------------- the truths

#: The value of a rule on the rows the law draws and within each ``W2``, keyed by the suffix of
#: the reading: ``""``, ``"_w2_0"`` and ``"_w2_1"``.
Values = dict[str, float]


def share_value(cell: Cell, share: Mapping[float, np.ndarray], z: float = 0.0) -> Values:
    """The value of a rule that treats ``share[w2]`` of the rows at each grid point of ``W1``.

    The trapezoid rule on :data:`~tests.studies._learned_rule_law.GRID`, with the known weight of
    the ``weights`` composition, whose jump at ``W1 = 0`` costs the rule up to 1e-5.
    """
    grid = base.GRID
    weight = compositions.weight(grid) if cell.composition == "weights" else np.ones_like(grid)
    mass = np.trapezoid(weight, grid)
    out = {}
    for w2 in base.W2_LEVELS:
        control = qbar0(cell, 0.0, grid, w2, z)
        treated = qbar0(cell, 1.0, grid, w2, z)
        mean = control + np.asarray(share[w2], dtype=float) * (treated - control)
        out[f"_w2_{int(w2)}"] = float(np.trapezoid(weight * mean, grid) / mass)
    return {"": float(np.mean(list(out.values())))} | out


def static_value(cell: Cell, arm: float, z: float = 0.0) -> Values:
    """The value of giving every row ``arm``."""
    return share_value(cell, dict.fromkeys(base.W2_LEVELS, np.full(base.GRID.size, arm)), z)


def _blip(model: Any, covariates: np.ndarray, z: float | None, *, scale: str) -> np.ndarray:
    """The fitted treatment effect of an outcome model at ``covariates``.

    ``scale="mean"`` is the package's clipped difference of means, whose sign is the plug-in
    rule, and ``scale="logit"`` the difference on the logit scale.
    """
    after = np.empty((len(covariates), 0)) if z is None else np.full((len(covariates), 1), z)
    arms = [
        predict_mean(
            model,
            np.hstack([np.full((len(covariates), 1), arm), covariates, after]),
            "classification",
        )
        for arm in (0.0, 1.0)
    ]
    if scale == "logit":
        return np.asarray(logit(arms[1]) - logit(arms[0]), dtype=float)
    return np.asarray(np.clip(arms[1], 0, 1) - np.clip(arms[0], 0, 1), dtype=float)


def _grid_shares(rule: Callable[[np.ndarray], np.ndarray]) -> dict[float, np.ndarray]:
    return {
        w2: np.asarray(rule(np.column_stack([base.GRID, np.full_like(base.GRID, w2)])), dtype=float)
        for w2 in base.W2_LEVELS
    }


def linear_shares(
    model: Any, covariates: int, level: float | None = None
) -> dict[float, np.ndarray]:
    r"""The share treated at each ``(W1, W2)`` by a rule linear in standard normal covariates.

    The rule treats where :math:`c_0 + c_1 W_1 + c_2 W_2 + \sum_j c_j X_j > 0`, so given
    ``(W1, W2)`` it treats with probability
    :math:`\Phi\{(c_0 + c_1 W_1 + c_2 W_2) / \lVert c_X \rVert\}`. The coefficients are read off
    the fitted effect on the logit scale at 0 and at each unit vector, at ``level`` of an
    intermediate.
    """
    points = np.vstack([np.zeros(covariates), np.eye(covariates)])
    effect = _blip(model, points, level, scale="logit")
    constant, slopes = effect[0], effect[1:] - effect[0]
    spread = np.linalg.norm(slopes[2:])
    return {
        w2: norm.cdf((constant + slopes[0] * base.GRID + slopes[1] * w2) / spread)
        for w2 in base.W2_LEVELS
    }


def _fold_values(cell: Cell, result: Any, view: Any, fold: int, z: float) -> tuple[Values, int]:
    """The value of one fold's refit rule, and the validation rows on which it is the fit's."""
    train, test = list(view.nuisance.folds)[fold]
    covariates = np.asarray(result.data.covariates, dtype=float)
    model = level = None
    if cell.rule == "plug_in":
        data = result.data
        design = (
            data.treatment_design(include_intermediate=True)
            if cell.composition == "levels"
            else data.treatment_design()
        )
        model = fit_on_rows(
            OUTCOME_LEARNERS[cell.learner](),
            np.asarray(design, dtype=float),
            np.asarray(data.outcome, dtype=float),
            np.asarray(data.weights, dtype=float),
            np.asarray(train),
            "classification",
            data.cluster,
        )
        level = z if cell.composition == "levels" else None

        def rule(points: np.ndarray) -> np.ndarray:
            return _blip(model, points, level, scale="mean") > 0.0

    else:
        rule = base.fold_rule(view, OUTCOME_LEARNERS[cell.learner](), fold)
    refit = np.asarray(rule(covariates), dtype=bool)
    stored = fold_rules(view.nuisance)
    if stored is None or not np.array_equal(refit, np.asarray(stored[:, fold], dtype=bool)):
        raise base.HarnessMismatch(f"fold {fold}: the refit rule is not the stored fold rule")
    if not np.array_equal(refit[test], base.rule_of(view)[test]):
        raise base.HarnessMismatch(f"fold {fold}: the refit rule is not the fit's rule")
    if cell.law == "exceptional":
        return static_value(cell, 0.0, z), len(test)
    shares = (
        _grid_shares(rule) if cell.covariates == 2 else linear_shares(model, cell.covariates, level)
    )
    return share_value(cell, shares, z), len(test)


def truths(cell: Cell, result: Any, z: float = 0.0) -> tuple[dict[str, float], int]:
    """The target of each reading of one result, and the validation rows checked.

    A split's target is the mean of its fold rules' values with the fold weights of the record,
    and a fit of several splits takes the mean over the splits.
    """
    totals: list[Values] = []
    checked = 0
    record = result.extra["learned_rule"]
    for split in range(len(record.splits)):
        view = split_mean_law.split_view(result, split) if len(record.splits) > 1 else result
        weights = record.splits[split].fold_weights
        parts = []
        for fold in range(len(weights)):
            values, rows = _fold_values(cell, result, view, fold, z)
            parts.append(values)
            checked += rows
        totals.append(
            {key: float(np.dot(weights, [values[key] for values in parts])) for key in parts[0]}
        )
    value = {key: float(np.mean([total[key] for total in totals])) for key in totals[0]}
    static = {tag: static_value(cell, arm, z) for tag, arm in (("none", 0.0), ("all", 1.0))}
    out = {}
    for tag in tags(cell):
        kind, _, stratum = tag.partition("_")
        suffix = f"_{stratum}" if stratum else ""
        out[tag] = value[suffix] - (static[kind][suffix] if kind in static else 0.0)
    return out, checked


# ------------------------------------------------------------------------ the readings


@dataclass(frozen=True)
class Reading:
    """One reported parameter of one fit beside its own target.

    Parameters
    ----------
    truth : float
        The value of the fit's own fold rules, less that of the comparator.
    estimate : float
        The reported estimate.
    std_error : float
        The reported standard error, or :data:`COPIED_SE` for a copied contrast.
    low, high : float
        The limits of the reported interval.
    covered : bool
        Whether that interval holds the target, to :data:`COPIED_TOLERANCE`.
    curve_std_error : float
        The standard error of the influence curve alone, which the package reported before it
        added the covariance between folds.
    squared_std_error : float
        The standard error with the sum of the squared transfers added in place of the
        covariance.
    copied : bool
        Whether the reported standard error is 0: the rule gives every row the comparator's arm.
    withheld : bool
        Whether the package withholds the interval. The limits are then missing and ``covered``
        is false.
    """

    truth: float
    estimate: float
    std_error: float
    low: float
    high: float
    covered: bool
    curve_std_error: float
    squared_std_error: float
    copied: bool
    withheld: bool = False


def _reported(estimate: Any, *truths: float) -> tuple[float, float, float, float, bool]:
    """Read the original estimate once.

    Score separation withholds the interval here, as the statuses of every study do, and leaves
    no limits behind. Any other status that refuses inference, such as out_of_range_plugin,
    stops the reading, even when it keeps finite diagnostic limits.
    """
    statuses = (*STUDY_WITHHELD, SEPARATED_SCORE_STATUS)
    se, low, high = reported_inference(estimate, strict=True, withheld_statuses=statuses)
    point = float(estimate.psi)
    held = estimate.inference in statuses
    if estimate.inference == SEPARATED_SCORE_STATUS:
        low, high = estimate.plugin_interval
    valid = np.isnan([low, high]).all() if held else low <= high
    if not valid or not np.isfinite([point, se, *truths]).all() or se < 0:
        raise RuntimeError(f"invalid estimate, truth or interval (rule L4): {estimate}")
    return point, se, low, high, held


def reading(estimate: Any, truth: float) -> Reading:
    """The :class:`Reading` of one estimate.

    Raises
    ------
    RuntimeError
        When the estimate carries no covariance between folds, so the study would measure the
        interval of the curve alone, or when a number is not finite.
    """
    if estimate.folds is None:
        raise RuntimeError(f"{estimate} carries no covariance between folds")
    point, std_error, low, high, held = _reported(estimate, truth)
    folds = estimate.folds
    squares = 0.0
    if not folds.dropped:
        squares = float(np.mean([np.sum(matrix**2) for matrix in folds.transfers]))
    return Reading(
        truth=truth,
        estimate=point,
        std_error=std_error if held else max(std_error, COPIED_SE),
        withheld=held,
        low=low,
        high=high,
        covered=not held and bool(low - COPIED_TOLERANCE <= truth <= high + COPIED_TOLERANCE),
        curve_std_error=max(float(np.sqrt(folds.influence_variance)), COPIED_SE),
        squared_std_error=max(float(np.sqrt(folds.influence_variance + squares)), COPIED_SE),
        copied=std_error < COPIED_SE,
    )


@dataclass(frozen=True)
class Measured:
    """The readings of one sample.

    Parameters
    ----------
    readings : dict of str to Reading
        One per name of :func:`reading_tags`.
    calls : dict of str to Reading
        The readings of ``result.contrast()`` on the difference of the learned value and a known
        regime's, keyed ``none`` and ``all``; empty without known regimes.
    rows_checked : int
        The validation rows whose refit rule is the fit's.
    solver_warnings : int
        The solver warnings of the fit and its refits.
    untargeted : float
        The learned value before targeting, of the first level and the first split.
    """

    readings: dict[str, Reading]
    calls: dict[str, Reading]
    rows_checked: int
    solver_warnings: int
    untargeted: float

    def jointly_covered(self, critical: float) -> bool:
        """Whether ``estimate +- critical * std_error`` holds the target of every value reading."""
        return all(
            not item.withheld and abs(item.estimate - item.truth) <= critical * item.std_error
            for tag, item in self.readings.items()
            if tag.startswith("value")
        )


def difference(values: np.ndarray) -> float:
    """The learned value less the known regime's, the function of ``result.contrast()``."""
    return float(values[0] - values[1])


def measured(cell: Cell, frame: pd.DataFrame, fold_seed: int) -> Measured:
    """Fit one sample of ``cell``, check its rules and return its readings."""
    found: dict[str, Reading] = {}
    calls: dict[str, Reading] = {}
    checked = 0
    with base.solver_warning_count() as count:
        results = fit(cell, frame, fold_seed)
        for z, result in results.items():
            targets, rows = truths(cell, result, z)
            checked += rows
            suffix = f"_z{int(z)}" if cell.composition == "levels" else ""
            for tag, name in tags(cell).items():
                found[f"{tag}{suffix}"] = reading(result.estimates[name], targets[tag])
            if cell.regimes and cell.composition is None:
                for tag, name in KNOWN.items():
                    built = result.contrast(difference, [VALUE, name])
                    calls[tag] = reading(built, targets[tag])
    untargeted = base.untargeted_estimate(results[LEVELS[0]])
    return Measured(found, calls, checked, count[0], untargeted)


def invalid_delivery(rows: pd.DataFrame, columns: tuple[str, ...]) -> str | None:
    """Check one new worker result, including a result restored from a shard."""
    required = {"estimate", "truth", "std_error", "covered", "withheld", *columns}
    if not required.issubset(rows):
        return f"missing delivery columns {sorted(required.difference(rows))}"
    flag = rows["withheld"]
    if not pd.api.types.is_numeric_dtype(flag) or not flag.isin([0, 1]).all():
        return "invalid withheld flag"
    held = flag.eq(1)
    for key in required - {"ci_upper", "ci_lower", "jointly_covered"}:
        if not np.isfinite(rows[key].to_numpy(dtype=float)).all():
            return f"non-finite {key}"
    for key in ("ci_lower", "ci_upper"):
        if key in rows and (
            not rows.loc[held, key].isna().all() or not np.isfinite(rows.loc[~held, key]).all()
        ):
            return f"{key} disagrees with withheld"
    if "ci_lower" in rows and (rows.ci_lower > rows.ci_upper).any():
        return "reversed limits"
    for key in ("covered", "rejected", "learned_covered", "covered_without", "jointly_covered"):
        if key in rows and not rows.loc[held, key].fillna(0).eq(0).all():
            return f"withheld row credited with {key}"
    return None


def require_delivery(records: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    """Refuse stale or mixed checkpoint schemas before projection."""
    error = invalid_delivery(pd.DataFrame(records), columns)
    if error:
        raise RuntimeError(error)


SHOWN_COLUMNS = (
    "withheld_count",
    "shown_replicates",
    "shown_coverage",
    "shown_ci_lower",
    "shown_ci_upper",
    "shown_se_ratio",
)


def shown_statistics(group: pd.DataFrame, record: StudyRecord) -> dict[str, float]:
    """Describe only issued intervals, without removing points from calibration."""
    if "withheld" not in group:
        return {}
    shown = group.loc[group["withheld"] == 0]
    n = len(shown)
    hits = int(shown["covered"].sum())
    pair = binary_pairs(len(group), len(group) - n, hits, 0, 0, 0)["shown_upper"]
    ci = (
        clopper_pearson(*pair, confidence_level=record.margins.confidence_level)
        if pair is not None
        else Interval(np.nan, np.nan)
    )
    values = spread_values(shown, truth_varies=record.truth_varies_by_replicate)
    spread = float(np.std(values, ddof=1)) if n > 1 and np.ptp(values) > 0 else 0.0
    return {
        "withheld_count": len(group) - n,
        "shown_replicates": n,
        "shown_coverage": hits / n if n else np.nan,
        "shown_ci_lower": ci.low,
        "shown_ci_upper": ci.high,
        "shown_se_ratio": float(shown["std_error"].mean()) / spread if spread else np.nan,
    }


def _masked(row: pd.Series) -> bool:
    if not any(key in row for key in SHOWN_COLUMNS):
        return False
    if not all(key in row for key in SHOWN_COLUMNS):
        raise ValueError("incomplete shown statistics")
    w, s = row["withheld_count"], row["shown_replicates"]
    if w < 0 or s < 0 or w + s != row["replicates"] or int(w) != w or int(s) != s:
        raise ValueError("invalid shown counts")
    if s and not np.isfinite([row[key] for key in SHOWN_COLUMNS[2:5]]).all():
        raise ValueError("incomplete shown coverage")
    return bool(w)


def coverage_upper(row: pd.Series) -> float:
    if not _masked(row):
        return float(row["coverage_ci_upper"])
    return float(row["shown_ci_upper"]) if row["shown_replicates"] else np.nan


def delivery_clause(
    name: str, *, statistic: str, judge: pf.Judge, applies: pf.Applies
) -> pf.Clause:
    """Use delivered lower and shown upper decision endpoints at each loss split."""
    original = pf.proportion_clause(name, statistic=statistic, judge=judge, applies=applies)
    empty = pf.Judged(-1.0, False)

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        if not _masked(row):
            return original.read(ctx, row)
        if not row["shown_replicates"]:
            return empty
        return judge(ctx, row, Interval(row["coverage_ci_lower"], row["shown_ci_upper"]))

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        assert original.candidates is not None
        if not _masked(row):
            return original.candidates(ctx, row)
        m, s, k = int(row["replicates"]), int(row["shown_replicates"]), ctx.k(row)
        hits = round(row["coverage"] * m)
        level = ctx.margins.confidence_level
        out = []
        for j in range(k + 1):
            result = empty
            if s:
                # Every lost replicate is imputed as shown. An empty observed
                # shown set stays a failure even if the completion adds intervals.
                pairs = binary_pairs(m, int(row["withheld_count"]), hits, k, j, 0)
                delivered, shown = pairs["delivered_floor"], pairs["shown_upper"]
                assert delivered is not None and shown is not None
                low = clopper_pearson(*delivered, confidence_level=level).low
                high = clopper_pearson(*shown, confidence_level=level).high
                result = judge(ctx, row, Interval(low, high))
            out.append((f"j={j} covered", result))
        return out

    return replace(original, read=read, candidates=candidates)
