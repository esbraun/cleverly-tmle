"""Common sampler, learners and measurements for sizing and study draws."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from typing import Any, Self
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.exceptions import CapabilityError, DataError, LongitudinalError
from cleverly.longitudinal import LTMLE, LearnedRegimen
from cleverly.longitudinal.learned import learn_fold_rules, learned_plan
from tests.studies import _learned_regimen_k3_law as three
from tests.studies import _learned_regimen_law as two
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.seeds import stream_seed
from tests.studies.learned_regimen_fold_covariance import CELLS, STUDY


class RestrictedOutcome(LogisticRegression):
    """A submodel with coefficients in the full coordinates used by grid_pair."""

    def __init__(self, kind: str) -> None:
        super().__init__(C=1e6, max_iter=1000)
        self.kind = kind

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Self:
        x = np.array(X, copy=True)
        if self.kind == "binary":
            x[:, [0, 2]] = 0
        if self.kind == "mean":
            x[:] = 0
        super().fit(x, y, sample_weight=sample_weight)
        if self.kind == "bic":
            eta = self.decision_function(x)
            null = logit(np.mean(y))
            gain = 2 * np.sum(y * (eta - null) - np.logaddexp(0, eta) + np.logaddexp(0, null))
            if gain <= x.shape[1] * np.log(len(y)):
                self.coef_[:] = 0
                self.intercept_[:] = null
        return self


class RestrictedFirst(RegressorMixin, BaseEstimator):
    def __init__(self, kind: str) -> None:
        self.kind = kind

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Self:
        self.mean_ = float(np.mean(y))
        self.model_: Any = None
        if self.kind == "binary":
            self.model_ = LinearRegression().fit(X[:, 1:2], y)
        if self.kind == "bic":
            full = two.declared_node1().fit(X, y)
            n = len(y)
            loss = n * np.log(max(np.mean((y - full.predict(X)) ** 2), 1e-300))
            if loss + full[0].n_output_features_ * np.log(n) < n * np.log(max(np.var(y), 1e-300)):
                self.model_ = full
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            return np.full(len(X), self.mean_)
        return self.model_.predict(X[:, 1:2] if self.kind == "binary" else X)


def configure(name: str, stack: ExitStack) -> Any:
    """Install a cell's coefficients for both the sampler and the quadrature."""
    cell = CELLS[name]
    if name in ("P2", "U6", "U9", "U10"):
        if name in ("U6", "U9"):
            b = 0.05 if name == "U9" else 0.0
            stack.enter_context(
                patch.multiple(
                    three,
                    L2_LOGIT=(0.4, 0.3, 0),
                    L3_LOGIT=(-0.2, 0.5, 0.6, 0, 0),
                    Y_BLIP1=(b, 0, 0),
                    Y_BLIP2=(b, 0, 0, 0),
                    Y_BLIP3=(b, 0, 0, 0, 0),
                )
            )
        return three
    if name != "P1":
        stack.enter_context(
            patch.multiple(two, Y_BLIP1=cell.first, Y_BLIP2=cell.second, L2_MEAN=(0.5, 0.2, 0))
        )
    if name in ("R1", "S7"):
        stack.enter_context(patch.multiple(two, G1=(0.8, -2.5), G2=(-2, 0.3, 0.4)))
    if name == "O3":
        stack.enter_context(
            patch.multiple(two, c1=lambda x: np.ones_like(x), c2=lambda x: np.ones_like(x))
        )
    if cell.learner in ("mean", "binary", "bic"):
        stack.enter_context(
            patch.object(two, "outcome_learner", lambda: RestrictedOutcome(cell.learner))
        )
        stack.enter_context(
            patch.dict(two.NODE1_LEARNERS, declared=lambda: RestrictedFirst(cell.learner))
        )
    return two


def fit(
    name: str,
    law: Any,
    sample: int,
    split: int,
    continuous: int,
    *,
    frame: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, Any]:
    cell = CELLS[name]
    if frame is None:
        frame = law.draw(cell.n, sample)
    if law is three:
        return frame, three.fit(
            frame, "adaptive" if cell.learner == "adaptive" else "declared", split
        )
    outcome = two.outcome_learner()
    pseudo = two.NODE1_LEARNERS["declared"]()
    options: dict[str, Any] = {}
    columns = dict(two.COLUMNS)
    if name == "O1":
        q = two.qbar0(frame.A1, frame.A2, frame.L2, frame.W1, frame.W2)
        frame["Y"] = np.where(
            frame.Y.notna(), 10 * np.random.default_rng(continuous).beta(4 * q, 4 * (1 - q)), np.nan
        )
        options["q_bounds"] = (0.0, 10.0)
        outcome = make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression())
    if name == "O3":
        columns.pop("censoring")
    if name in ("O2", "S7"):
        columns.update(
            treatment_probabilities=np.column_stack(
                [two.g1(frame.W1, frame.W2), two.g2(frame.L2, frame.A1)]
            ),
            censoring_probabilities=np.column_stack([two.c1(frame.W1), two.c2(frame.L2)]),
        )
    if name == "S7":
        options["g_bounds"] = (0.00001, 1.0)
    if name == "S6":
        settings = {"n_estimators": 50, "max_depth": 2, "learning_rate": 0.1, "random_state": 0}
        outcome = GradientBoostingClassifier(**settings)
        pseudo = GradientBoostingRegressor(**settings)
    result = LTMLE(
        LearnedRegimen(fold_covariance=name != "N1"),
        n_folds=cell.folds,
        random_state=split,
        outcome_learner=outcome,
        pseudo_learner=pseudo,
        treatment_learner=two.nuisance_learner(),
        censoring_learner=two.nuisance_learner(),
        **options,
    ).fit(frame, **columns)
    if name in ("O1", "S6"):
        rules = learn_fold_rules(
            result.data,
            learned_plan(LearnedRegimen(), result.data),
            folds=result.folds,
            scaler=result.scaler,
            outcome_learner=outcome,
            pseudo_learner=pseudo,
        )
        np.testing.assert_array_equal(rules.assignments, result.learned_regimen.fold_rules)
    return frame, result


def seeds_for(name: str, mode: str, index: int, record: StudyRecord = STUDY) -> list[int]:
    return [
        stream_seed(record, mode, name, index, part) for part in ("sample", "folds", "continuous")
    ]


def sample(name: str, seed: int) -> pd.DataFrame:
    with ExitStack() as stack:
        law = configure(name, stack)
        return law.draw(CELLS[name].n, seed)


def draw(
    name: str,
    mode: str,
    index: int,
    *,
    frame: pd.DataFrame | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    registered = frame is not None
    if seeds is None:
        seeds = seeds_for(name, mode, index)
    row: dict[str, Any] = {
        "cell": name,
        "mode": mode,
        "replicate": index,
        "seeds": seeds,
        "shown": False,
        "fallback": False,
        "corrected": False,
        "plugin": None,
        "covered": None,
    }
    with ExitStack() as stack:
        law = configure(name, stack)
        try:
            frame, result = fit(name, law, *seeds, frame=frame)
        except (CapabilityError, DataError, LongitudinalError) as exc:
            return dict(
                row,
                status="refused",
                cause=f"{type(exc).__name__}: {getattr(exc, 'reason', str(exc))}",
            )
        if name == "primary" and registered:
            row["initial_estimate"] = two.untargeted_estimate(result)
        e = result[law.ESTIMAND]
        if name in ("O1", "S6"):
            # All rules have one value. Bypass the cached static values of the study law.
            truth = two.static_values.__wrapped__()[0.0, 0.0] * (10 if name == "O1" else 1)
            np.testing.assert_allclose(
                two.curve_variance(result), e.curve_std_error**2, rtol=1e-8, atol=0
            )
        else:
            learner = "adaptive" if CELLS[name].learner == "adaptive" else "declared"
            harness = law.harness(result, frame, learner)
            truth = harness.truth
            row["oracle_se"] = harness.oracle_se
            if learner == "adaptive":
                row.update(law.weight_errors(result, frame))
        row.update(corrected=e.folds is not None, fallback=e.folds is None and name != "N1")
        if name == "N2" and e.folds is not None:
            squared = float(np.sum(e.folds.transfers[0] ** 2))
            e = replace(e, folds=None, variance=e.curve_std_error**2 + squared)
        row.update(bound_ratio=e.bound_ratio, omission_reach=e.omission_reach)
        lo, hi = e.plugin_interval
        shown = e.supplies_inference
        return dict(
            row,
            status=e.inference,
            cause="" if shown else e.inference,
            shown=shown,
            estimate=e.psi,
            truth=truth,
            se=e.plugin_std_error,
            low=lo,
            high=hi,
            plugin=bool(lo <= truth <= hi),
            covered=bool(e.ci[0] <= truth <= e.ci[1]) if shown else None,
        )
