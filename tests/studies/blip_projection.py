r"""Declared evidence for :class:`~cleverly.longitudinal.BlipProjection` (X99, plan rev 6.6, 5).

**Status: run and registered 2026-12-01.**  The declared run at ``08459dcf`` passed every gated
row on four cloud runners (``tests/canonical/blip_projection/``), with no failed fit.  The
declaration commit follows the pilot path of
plan 5.4, read over all 37 gated rows: no step-3 leg is confirmed and neither step-4 stop fires
(``tests/studies/blip_projection_pilot/declaration-reading/``), and N-sl's paired oracle
diagnostic reads as N-sl does (``blip_projection_pilot/nsl-cloud/oracle.csv``).  Two design
changes were made before it, each read on pilots and never on the ``property`` stream: P-is is
a reporting cell (:data:`REPORTING_CALIBRATION`), and the size rule declares Q-cf and V-cf at
:data:`N_LARGE`.  From here no margin, sample size, replicate count, law, learner, fold count or
seed moves.  This module declares every scene and cell of plan section 5.3,
the fit each cell runs and the reading of each row; :mod:`tests.studies.blip_projection_properties`
writes the rows, reads the verdicts and runs the pilots, and
``tests/canonical/blip_projection/regenerate.py`` is the declared run.  The study is in
:func:`~tests.studies.evidence.registry.registered`.
``tests/unit/test_blip_projection_design.py`` recomputes every number the plan quotes from
:mod:`tests.studies.blip_projection_laws` and :mod:`tests.studies.blip_projection_sizing`.

The ladder (L-1000, L-2000) is the separate ``reporting`` record of
:mod:`tests.studies.blip_projection_ladder`: its primary is L-1000 and its property cell L-2000.

The subject is the coefficient vector :math:`\beta_t` of the :math:`w`-weighted projection of
each node's blip onto its features, by the two-stage TMLE of
``docs/technical-reference/blip-projections.md``.  No external implementation targets it, so
the study is Python property evidence; ``StructuralNestedMean`` is a related comparison on the
draws of law S (where the blip is in the span) and of law P0 (where it is not).

A **scene** draws one sample stream of one law at one size and runs one or more fits on each
draw; a **reader** turns one fit of one scene into one row of one property cell.  Every scene
has its own named stream (:func:`sample_seed`, :func:`fit_seed`):
``stream_seed(STUDY, <stage>, <scene>, replicate)`` with the stage ``"property_sample"`` /
``"property_fit"`` for the declared run, ``"pilot_sample"`` / ``"pilot_fit"`` for the pilots and
``"extpilot_sample"`` / ``"extpilot_fit"`` for the extended pilots (plan 5.4, steps 1 and 2), and
``"smoke_*"`` for the timing smoke, so no two stages share a draw.  A paired scene reads its
source's stream (:attr:`Scene.stream`): SNM-S fits ``StructuralNestedMean`` and S-cf's fit on
S-cf's draws, and SNM-P0's paired ``BlipProjection`` reads SNM-P0's, each in a key of its own so
a failed structural fit costs no gated row (review minor 3).

========================  ======  =====  ==============================================================
scene                     n       R      fits, rows and reading
========================  ======  =====  ==============================================================
``p_cf``                  4,000   4,400  law P, saturated fits, ten folds: 5 coefficients + 1 joint Wald
``p_is``                  4,000   4,400  law P, saturated fits, ``n_folds=1``: 5 + 1, reported
                                         (:data:`REPORTING_CALIBRATION`)
``q_cf``                  16,000  4,400  law Q (node-1 censoring, stage B at nodes 2, 3;
                                         :data:`N_LARGE`): 7 + 1
``k_cf``                  4,000   4,400  law K (three-level node 2, multinomial): 8 + 1
``s_cf``                  4,000   4,400  law S, the same learners: 7 + 1
``snm_s``                 4,000   4,400  S-cf's draws: ``StructuralNestedMean`` (7 diagnostic) and its
                                         paired difference to S-cf's fit (7, reported)
``v_cf``                  16,000  4,400  law V (survival, the risk at node 3; :data:`N_LARGE`):
                                         5 + 1
``n_sl``                  4,000   4,400  law N, the study Super Learner, five folds: 5 + 1
``d_q``                   4,000   4,400  law P, intercept-only outcome, right mechanisms: 1 robustness
                                         row (node 2's intercept) and 4 bias rows
``d_g``                   4,000   4,400  law P, right outcome, intercept-only treatment: 1 + 4
``d_pi``                  4,000   4,400  law Q, intercept-only node-1 retention: 2 + 3
``d_r``                   4,000   4,400  law Q, intercept-only stage-B regressions: 2 + 3
``c_later``               4,000   1,000  law P, the curve without the later-node terms (M4): 3
``c_pre``                 4,000   1,000  law Q, complete-case stage B (M9): 2
``c_v``                   4,000   1,000  law P, stage A on the features alone (M3): 1
``c_untargeted``          4,000   2,000  law P, D-Q's learners, no fluctuation at any node: 3
``snm_p0``                4,000   4,400  law P0: ``StructuralNestedMean`` (3, descriptive)
``p0_paired``             4,000   4,400  SNM-P0's draws: ``BlipProjection`` (3 positive bias rows)
``l_1000``, ``l_2000``    1,000;  1,000  law N, N-sl's fit: 5 each, the ladder's own record
                          2,000
========================  ======  =====  ==============================================================

A robustness row is one whose limit with both nuisances wrong misses the truth by at least
0.3 SD (:data:`WITNESSED`, review M2); a D-* row without that witness is read as a bias check in
:data:`BIAS`, the same 0.10 SD equivalence without the union band.

**The learned cell.**  N-sl fits rev 6.1's study Super Learner (:func:`study_super_learner`)
for every nuisance with five outer folds (:data:`LEARNED_FOLDS`), as do the ladder's fits; Eric
chose both on 2026-11-30 (decision card, 15:28Z).  The timing smoke priced plan rev 6.2's default
library at about 1,070 s a fit at n = 4,000, past plan 5.6's budget, so the cell takes 5.6's
fallback.  Its parametric members carry the squares of the continuous columns, which law N's
mechanisms and outcome need (review M3), and its booster is an early-stopped CatBoost
(:class:`EarlyStoppedCatBoost`, Eric's guidance of 2026-11-30), from the ``study`` extra.  Every
law-N row records its fit's nuisance errors against the law's exact conditionals
(:func:`nuisance_errors`).  It is the adaptive arm of an estimator study: it shows the estimator
in the rate regime and certifies no learner (``guide/decisions.md``, 2026-11-30).  The choices
are switches (:data:`N_LEARNERS`, :data:`LEARNED_FOLDS`, :data:`BOOSTER`); moving one is a
design change under a fresh declaration.

**Study-only variants.**  The four controls break one line of the shipped estimator for the
duration of one fit (:func:`variant`), with the anchors the unit tests' mutations M3, M4 and M9
use, and D-R swaps the stage-B learner alone (:class:`StageBLearner`), which the public API
cannot do because ``pseudo_learner`` also fits stage A's sequential regressions.

**Red rows** are read by :data:`RED_READING`, declared before any run (plan 5.5).
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import os
import textwrap
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone

from tests.parallel import STUDY_JOBS
from tests.studies import blip_projection_laws as laws
from tests.studies import blip_projection_sizing as sizing
from tests.studies.evidence import replication
from tests.studies.evidence.properties import PropertyCell
from tests.studies.evidence.registry import ROOT, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed
from tests.studies.point_study_helpers import primary_rows

SLUG = "blip-projection"
SEED = 20269901
RESAMPLING_SEED = 2026990101
IMPLEMENTATION = "cleverly"
#: The share of a cell's replicates that may fail to fit before the cell is red.
FAILURE_BOUND = 0.01

N = 4_000
N_FOLDS = 10
R_CAL = sizing.R_CAL
R_ROBUST = 4_400
#: The size of the calibration cells the size rule moves (plan 5.3; re-review 2 major 2).  The
#: rule, fixed 2026-11-30 before the declaration (``blip_projection_properties.size_rule``): a
#: calibration cell whose extended pilot shows a row with an empirical SD more than three Monte
#: Carlo SEs above the law's exact efficient SD while its SE ratio is below 0.98 (an excess the
#: reported SE does not carry) is declared at the smallest size at which a 2,000-draw size
#: diagnostic on the ``vdiag`` stream shows no such row.  The cause is a finite-sample variance
#: term of the saturated fits in small cells under large inverse weights, not a defect: the
#: reported SE is above the exact efficient SD on every row.  At n = 4,000 the rule moves V-cf
#: (node 3: about 1,700 units at risk over 64 history cells; joint coverage 0.927, SE ratios
#: 0.968-1.012) and Q-cf (node-2 intercept SD 7% above the efficient SD, SE ratio 0.964; joint
#: coverage 0.9325).  At 16,000 neither shows the signature.  Plan 5.4 allows a design change,
#: not a larger R.
N_LARGE = 16_000
#: The calibration cells declared at :data:`N_LARGE`.
LARGE_SCENES = ("q_cf", "v_cf")
R_CONTROL = 1_000
#: C-untargeted (intercept-only outcome, no fluctuation) misses by -0.79, +0.71 and +1.04
#: efficient SDs at node 2; 2,000 replicates clear the 0.10 SD margin on each row with
#: probability above 0.999 even at an own SD 10% above the efficient one (review minor 6).
R_UNTARGETED = 2_000
#: SNM-P0's paired rows are gated bias rows: at R = 1,000 a 99% interval inside 0.10 SD passes
#: an unbiased row with only 0.44, so they run at the calibration R (review B1).
R_SNM_P0 = 4_400
R_LADDER = 1_000
#: The primary's five estimands are gated on bias equivalence inside 0.10 SD, so it runs at
#: R = 4,400 like every gated bias row (review B1); the guide's floor of 1,000 is for 0.25.
PRIMARY_REPLICATES = 4_400
PRIMARY_N = N
#: The projection weight at every node, ``1 + 0.5 W`` (law N: ``1 + 0.5 W2``).
WEIGHT_SLOPE = 0.5

#: The learned cells' learners: ``"study_super_learner"`` (rev 6.1's fallback of plan 5.6, the
#: declaration) or ``"default"`` (the default library of plan rev 6.2).  A documented switch.
N_LEARNERS: Literal["default", "study_super_learner"] = "study_super_learner"
#: The outer folds of the learned cells (N-sl and the ladder): five, where every other cell
#: fits ten.  A documented switch, like :data:`N_LEARNERS`; the smoke's ``--n-folds`` prices
#: others.
LEARNED_FOLDS = 5


# ---------------------------------------------------------------------------------- learners


class CellMeans(BaseEstimator):
    """The weighted mean of the target in each cell of the design's rows: the saturated fit.

    Every design of the finite laws is a few binary columns, so a cell mean is the
    nonparametric maximum-likelihood fit, and it contains every sequential regression of the
    law.  A saturated logistic GLM is the same model but has no finite estimate in a cell whose
    rows hold one label, which a sample of 4,000 reaches among a regimen's followers in a
    fold; the cell mean is then 0 or 1, which the targeting's probability shrink takes.  A cell
    the fit never saw predicts the overall mean.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> CellMeans:
        rows = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float).reshape(-1)
        weights = np.ones_like(target) if sample_weight is None else np.asarray(sample_weight)
        cells, index = np.unique(rows, axis=0, return_inverse=True)
        index = np.asarray(index).reshape(-1)
        totals = np.bincount(index, weights=weights * target, minlength=len(cells))
        masses = np.bincount(index, weights=weights, minlength=len(cells))
        seen = masses > 0
        self.cells_ = cells[seen]
        self.means_ = totals[seen] / masses[seen]
        self.mean_ = float(np.sum(weights * target) / np.sum(weights))
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict(self, X: Any) -> np.ndarray:
        rows = np.asarray(X, dtype=float)
        out = np.full(rows.shape[0], self.mean_)
        if self.cells_.shape[1] == 0:
            return out
        both = np.vstack([self.cells_, rows])
        _, index = np.unique(both, axis=0, return_inverse=True)
        index = np.asarray(index).reshape(-1)
        lookup = dict(zip(index[: len(self.cells_)].tolist(), self.means_.tolist(), strict=True))
        found = np.asarray([lookup.get(k, np.nan) for k in index[len(self.cells_) :].tolist()])
        return np.where(np.isnan(found), out, found)

    def predict_proba(self, X: Any) -> np.ndarray:
        p = self.predict(X)
        return np.column_stack([1.0 - p, p])


def _saturated_outcome() -> Any:
    return CellMeans()


def _mechanism() -> Any:
    from cleverly.learners import GLM

    # Every treatment and censoring law of P, Q, K, S, V and P0 is main-terms logistic (law K's
    # node 2 multinomial) in its design, so main terms are the exact model class.  ``auto``
    # reads two labels as binomial and law K's three as multinomial.
    return GLM()


class Constant(BaseEstimator):
    """The weighted mean of the target, whatever the design: an intercept-only fit.

    The study's clearly wrong nuisance (plan 5.3, D-*; review M2): as an outcome or stage-B
    regression it ignores the whole history, as a treatment or retention mechanism it is the
    marginal rate, which keeps positivity.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Constant:
        target = np.asarray(y, dtype=float).reshape(-1)
        weights = np.ones_like(target) if sample_weight is None else np.asarray(sample_weight)
        self.mean_ = float(np.sum(weights * target) / np.sum(weights))
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.full(np.asarray(X).shape[0], self.mean_)

    def predict_proba(self, X: Any) -> np.ndarray:
        p = self.predict(X)
        return np.column_stack([1.0 - p, p])


class ByWidth(BaseEstimator):
    """``narrow`` on a design of exactly ``width`` columns, ``wide`` on every other.

    On law Q the full-panel retention of node 1 is the only censoring fit on the two columns
    ``(W, A1)``; every stage-A censoring design of a node-2 or node-3 sub-panel is wider.
    """

    def __init__(self, narrow: Any = None, wide: Any = None, width: int = 2) -> None:
        self.narrow = narrow
        self.wide = wide
        self.width = width

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> ByWidth:
        chosen = self.narrow if np.asarray(X).shape[1] == self.width else self.wide
        self.model_ = clone(chosen).fit(X, y, sample_weight=sample_weight)
        self.classes_ = getattr(self.model_, "classes_", None)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(X))


class SquaresOfContinuous(BaseEstimator, TransformerMixin):
    """The design with the square of every non-binary column appended.

    ``GLM(interactions=2)`` forms products of *distinct* columns only, and law N's mechanisms
    and outcome carry :math:`W_1^2` (review M3).  A binary column's square is the column, so
    only the columns with more than two values are squared, which keeps the design full rank.
    """

    def fit(self, X: Any, y: Any = None) -> SquaresOfContinuous:
        rows = np.asarray(X, dtype=float)
        self.continuous_ = np.array(
            [np.unique(rows[:, j]).size > 2 for j in range(rows.shape[1])], dtype=bool
        )
        return self

    def transform(self, X: Any) -> np.ndarray:
        rows = np.asarray(X, dtype=float)
        return np.column_stack([rows, rows[:, self.continuous_] ** 2])


class EarlyStoppedCatBoost(BaseEstimator):
    """CatBoost with early stopping on an internal validation split (Eric, 2026-11-30).

    A fifth of the training rows (stratified for a classifier whose every class has two
    members) is held out; the booster fits
    at most ``iterations`` trees on the rest, stops after ``patience`` rounds without a gain
    on the held-out loss and keeps its best iteration.  Training requests one thread.
    Prediction calls omit the thread count and use the backend default.
    """

    def __init__(
        self,
        kind: Literal["classifier", "regressor"] = "classifier",
        depth: int = 3,
        iterations: int = 300,
        learning_rate: float = 0.08,
        patience: int = 30,
        random_state: int | None = None,
    ) -> None:
        self.kind = kind
        self.depth = depth
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.patience = patience
        self.random_state = random_state

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> EarlyStoppedCatBoost:
        from catboost import CatBoostClassifier, CatBoostRegressor, Pool
        from sklearn.model_selection import train_test_split

        rows = np.asarray(X, dtype=float)
        target = np.asarray(y).reshape(-1)
        weights = np.ones(len(target)) if sample_weight is None else np.asarray(sample_weight)
        seed = 0 if self.random_state is None else int(self.random_state) % (2**31)
        classify = self.kind == "classifier"
        counts = np.unique(target, return_counts=True)[1] if classify else np.array([])
        # A class of one member cannot be stratified (re-review 2 nit 3): the split is then
        # unstratified, and a class the training part missed is moved into it.
        stratify = target if classify and counts.size > 1 and counts.min() > 1 else None
        train, held = train_test_split(
            np.arange(len(target)), test_size=0.2, random_state=seed, stratify=stratify
        )
        if classify and stratify is None:
            missing = np.isin(target[held], target[train], invert=True)
            train, held = np.concatenate([train, held[missing]]), held[~missing]
        options = {
            "depth": self.depth,
            "iterations": self.iterations,
            "learning_rate": self.learning_rate,
            "random_seed": seed,
            "thread_count": 1,
            "verbose": False,
            "allow_writing_files": False,
            "use_best_model": True,
            "od_type": "Iter",
            "od_wait": self.patience,
        }
        model = CatBoostClassifier(**options) if classify else CatBoostRegressor(**options)
        model.fit(
            rows[train],
            target[train],
            sample_weight=weights[train],
            eval_set=Pool(rows[held], target[held], weight=weights[held]),
        )
        self.model_ = model
        self.best_iteration_ = int(model.get_best_iteration() or 0)
        if classify:
            self.classes_ = np.asarray(model.classes_, dtype=float)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(np.asarray(X, dtype=float)), dtype=float).reshape(-1)

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(np.asarray(X, dtype=float)))


#: The study Super Learner's booster member: ``"catboost"`` (Eric, 2026-11-30: early stopping
#: on an internal split, depth 3, at most 300 trees) or ``"hist"`` (scikit-learn's
#: ``HistGradientBoosting``, rev 6.1).  A documented switch, like :data:`N_LEARNERS`.
BOOSTER: Literal["catboost", "hist"] = "catboost"


def require_study_extra() -> None:
    """Stop a run whose learned cells need CatBoost when the ``study`` extra is absent.

    The learned cells' fits would otherwise fail one by one into the failure record.  A study
    runner installs the extra with ``uv sync --extra dev --extra study``.
    """
    import importlib.util

    learned = N_LEARNERS == "study_super_learner" and BOOSTER == "catboost"
    if learned and importlib.util.find_spec("catboost") is None:
        raise SystemExit(
            "the learned cells fit CatBoost: install the study extra "
            "(uv sync --extra dev --extra study) before this run"
        )


class LawNOracle(BaseEstimator):
    """Law N's exact nuisance as a fixed learner: the paired oracle diagnostic of N-sl (plan 5.5).

    A learner sees an unnamed design, so the oracle reads its role from its constructor and the
    nuisance from the design's width, in the column orders the package builds on law N (checked
    by the design test): treatment ``(W1, W2)`` for ``A1`` and ``(W1, W2, L2, A1)`` for ``A2``;
    censoring ``(W1, W2, A1)`` for ``C1`` and ``(W1, W2, L2, A1, A2)`` for ``C2``; outcome
    ``(W1, W2, L2)`` and ``(W1, W2, L2, A1)``, fitted among one regimen's followers; pseudo
    ``(W1, W2)`` for node 1's time-1 regression and ``(W1, W2, A1)`` for stage B at node 2.

    A regimen-stratified fit does not carry the regimen in its design, so the oracle looks its
    training rows up in ``frame`` by ``W1`` (continuous, so unique) and reads the regimen from
    their observed treatments, which every follower shares.  Stage B fits a component of
    :math:`F` scaled by its fold's range; the oracle picks the component of
    :func:`stage_b_target`'s :math:`F` whose affine map best fits the scaled targets on the
    training rows (their ``L2`` looked up), and predicts that map of the exact regression.  A
    diagnostic, not a gated fit: nothing of the gated run reads it.
    """

    def __init__(self, role: str = "treatment", frame: pd.DataFrame | None = None) -> None:
        self.role = role
        self.frame = frame

    def _lookup(self, X: np.ndarray) -> pd.DataFrame:
        assert self.frame is not None
        index = pd.Index(self.frame["W1"].to_numpy(float))
        position = index.get_indexer(X[:, 0])
        if (position < 0).any():
            raise ValueError("a design row's W1 is not in the oracle's frame")
        return self.frame.iloc[position]

    def _regimen(self, X: np.ndarray, column: str) -> float:
        values = np.unique(self._lookup(X)[column].to_numpy(float))
        if values.size != 1:
            raise ValueError(f"the training rows do not share one {column}: {values}")
        return float(values[0])

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> LawNOracle:
        X = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float).reshape(-1)
        width = X.shape[1]
        self.width_ = width
        self.classes_ = np.array([0.0, 1.0])
        if self.role == "outcome":
            self.a2_ = self._regimen(X, "A2")
            if width == 3:
                self.a1_ = self._regimen(X, "A1")
        elif self.role == "pseudo" and width == 2:
            self.a1_ = self._regimen(X, "A1")
        elif self.role == "pseudo" and width == 3:
            rows = self._lookup(X)
            w1, w2, a1, l2 = (rows[c].to_numpy(float) for c in ("W1", "W2", "A1", "L2"))
            components = _law_n_f(w1, w2, a1, l2)
            best = None
            for j in range(components.shape[1]):
                design = np.column_stack([np.ones_like(target), components[:, j]])
                coef, *_ = np.linalg.lstsq(design, target, rcond=None)
                sse = float(np.sum((design @ coef - target) ** 2))
                if best is None or sse < best[0]:
                    best = (sse, j, coef)
            assert best is not None
            _, self.component_, self.map_ = best
        return self

    def _mean(self, X: Any) -> np.ndarray:
        law_n = laws.LAW_N
        X = np.asarray(X, dtype=float)
        w1, w2 = X[:, 0], X[:, 1]
        role, width = self.role, X.shape[1]
        if role == "treatment" and width == 2:
            return np.asarray(law_n.a1(w1, w2))
        if role == "treatment" and width == 4:
            return np.asarray(law_n.a2(w1, w2, X[:, 3], X[:, 2]))
        if role == "censoring" and width == 3:
            return np.asarray(law_n.c1(w1, w2, X[:, 2]))
        if role == "censoring" and width == 5:
            return np.asarray(law_n.c2(w1, w2, X[:, 2], X[:, 4]))
        if role == "outcome" and width == 3:
            return np.asarray(law_n.y(w1, w2, self.a1_, X[:, 2], self.a2_))
        if role == "outcome" and width == 4:
            return np.asarray(law_n.y(w1, w2, X[:, 3], X[:, 2], self.a2_))
        if role == "pseudo" and width == 2:
            p = law_n.l2(w1, w2, self.a1_)
            return np.asarray(
                p * law_n.y(w1, w2, self.a1_, 1.0, 0.0)
                + (1.0 - p) * law_n.y(w1, w2, self.a1_, 0.0, 0.0)
            )
        if role == "pseudo" and width == 3:
            exact = stage_b_target(w1, w2, X[:, 2])[:, self.component_]
            return np.asarray(self.map_[0] + self.map_[1] * exact)
        raise ValueError(f"no law-N oracle for role {role!r} on a design of width {width}")

    def predict(self, X: Any) -> np.ndarray:
        return self._mean(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        p = np.clip(self._mean(X), 0.0, 1.0)
        return np.column_stack([1.0 - p, p])


def run_oracle_fit(frame: pd.DataFrame, seed: int) -> Any:
    """N-sl's fit of ``frame`` with :func:`oracle_learners` in place of the study Super Learner."""
    from cleverly.longitudinal import BlipProjection

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BlipProjection(
            sorted(_features("N")),
            features=_features("N"),
            weights=_weights("N"),
            weights_kind="known",
            n_folds=LEARNED_FOLDS,
            simultaneous=False,
            random_state=seed,
            **oracle_learners(frame),
        ).fit(frame, **_columns("N"))


def oracle_learners(frame: pd.DataFrame) -> dict[str, Any]:
    """:class:`LawNOracle` for every nuisance of a law-N fit on ``frame``."""
    return {
        f"{role}_learner": LawNOracle(role, frame)
        for role in ("outcome", "treatment", "censoring", "pseudo")
    }


def study_super_learner() -> dict[str, Any]:
    """Rev 6.1's study Super Learner for law N, with squared terms (review M3).

    For the outcome and the mechanisms: a main-terms logistic GLM, a degree-2 logistic GLM
    (pairwise products and the square of every continuous column) and a shallow booster
    (:data:`BOOSTER`).  For stage B (``pseudo_learner``, which also fits stage A's earlier
    regressions): main-terms and degree-2 linear regressions, a cubic spline in every column
    (interior knots at -0.5, 0, 0.5) and the same booster as a regressor.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer

    from cleverly.learners import GLM, SuperLearner

    if BOOSTER == "catboost":
        classifier: Any = EarlyStoppedCatBoost("classifier")
        regressor: Any = EarlyStoppedCatBoost("regressor")
    else:
        booster = {"max_depth": 2, "learning_rate": 0.05, "max_iter": 150, "l2_regularization": 1.0}
        classifier = HistGradientBoostingClassifier(**booster)
        regressor = HistGradientBoostingRegressor(**booster)
    classify = SuperLearner(
        [
            GLM(family="binomial"),
            make_pipeline(SquaresOfContinuous(), GLM(family="binomial", interactions=2)),
            classifier,
        ]
    )
    regress = SuperLearner(
        [
            GLM(family="gaussian"),
            make_pipeline(SquaresOfContinuous(), GLM(family="gaussian", interactions=2)),
            make_pipeline(
                SplineTransformer(degree=3, knots=np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0]])),
                LinearRegression(),
            ),
            regressor,
        ]
    )
    return {
        "outcome_learner": classify,
        "treatment_learner": clone(classify),
        "censoring_learner": clone(classify),
        "pseudo_learner": regress,
    }


#: Learner sets by name: each a function returning ``BlipProjection`` keyword arguments.
LEARNERS: dict[str, Callable[[], dict[str, Any]]] = {
    "saturated": lambda: {
        "outcome_learner": _saturated_outcome(),
        "treatment_learner": _mechanism(),
        "censoring_learner": _mechanism(),
    },
    # The clearly wrong nuisances of the robustness cells (review M2): each intercept-only.
    "wrong_q": lambda: {
        "outcome_learner": Constant(),
        "treatment_learner": _mechanism(),
        "censoring_learner": _mechanism(),
    },
    "wrong_g": lambda: {
        "outcome_learner": _saturated_outcome(),
        "treatment_learner": Constant(),
        "censoring_learner": _mechanism(),
    },
    "wrong_pi": lambda: {
        "outcome_learner": _saturated_outcome(),
        "treatment_learner": _mechanism(),
        "censoring_learner": ByWidth(Constant(), _mechanism()),
    },
    "learned": lambda: (
        {
            "outcome_learner": None,
            "treatment_learner": None,
            "censoring_learner": None,
            "pseudo_learner": None,
        }
        if N_LEARNERS == "default"
        else study_super_learner()
    ),
}


#: The nuisance errors a learned fit records beside its rows (review M3, re-review 2 major 1),
#: each the root mean square of the out-of-fold fit less law N's exact conditional, named by
#: the node whose fit holds it and, for an outcome regression, the arm.  Node 1's fit (the full
#: panel): its mechanisms of ``A1`` and ``A2``, the node-1 retention, and its time-2 outcome
#: regression, whose regimens hold ``A2 = 0``, on the rows following them.  Node 2's fit (the
#: sub-panel of units retained at node 1): its own ``A2`` mechanism and its outcome regression at
#: ``A2 = 1`` (the arm that carries ``sin(pi W1)``) and at ``A2 = 0``, on every row of the
#: sub-panel.  Stage B at node 2 (:func:`stage_b_target`): the initial regression of the
#: components of :math:`F`, the ``b`` part (:math:`w\varphi\gamma_2`) and the ``M`` part
#: (:math:`\mathrm{vech}(w\varphi\varphi^\top)`) pooled over their components, on every row,
#: against the exact target, so the ``b`` part carries stage A's error in :math:`F` as well.
NUISANCE_COLUMNS = (
    "rmse_g1_n1",
    "rmse_g2_n1",
    "rmse_retention_n1",
    "rmse_outcome_n1_a0",
    "rmse_g2_n2",
    "rmse_outcome_n2_a1",
    "rmse_outcome_n2_a0",
    "rmse_stage_b_n2_b",
    "rmse_stage_b_n2_m",
)


def _rmse(found: Any, truth: Any) -> float:
    return float(np.sqrt(np.mean((np.asarray(found, dtype=float) - truth) ** 2)))


def stage_b_target(w1: Any, w2: Any, a1: Any) -> np.ndarray:
    r"""Law N's stage-B target at node 2, ``(n, 9)`` in :func:`blip._components`' order.

    :math:`R_1(W, A_1) = \sum_{l} P(L_2 = l \mid W, A_1)\,F(W, A_1, l)`, with
    :math:`F = (w\varphi\gamma_2, \mathrm{vech}(w\varphi\varphi^\top))`,
    :math:`\varphi = (1, L_2, A_1)`, :math:`\gamma_2` the node-2 blip and :math:`w = 1 + 0.5W_2`.
    No censoring indicator enters :math:`L_2`'s conditional, so the regression among the
    units retained at node 1 is this sum.
    """
    law_n = laws.LAW_N
    w1, w2, a1 = (np.asarray(x, dtype=float) for x in (w1, w2, a1))
    total = np.zeros((w1.size, 9))
    for l2 in (0.0, 1.0):
        p1 = law_n.l2(w1, w2, a1)
        mass = p1 if l2 else 1.0 - p1
        total += mass[:, None] * _law_n_f(w1, w2, a1, np.full_like(w1, l2))
    return total


def _law_n_f(w1: Any, w2: Any, a1: Any, l2: Any) -> np.ndarray:
    r"""Law N's node-2 :math:`F = (w\varphi\gamma_2, \mathrm{vech}(w\varphi\varphi^\top))`."""
    law_n = laws.LAW_N
    w1, w2, a1, l2 = (np.asarray(x, dtype=float) for x in (w1, w2, a1, l2))
    weight = law_n.weight(w2)
    upper = np.triu_indices(3)
    gamma = law_n.y(w1, w2, a1, l2, 1.0) - law_n.y(w1, w2, a1, l2, 0.0)
    phi = np.column_stack([np.ones_like(w1), l2, a1])
    outer = phi[:, :, None] * phi[:, None, :]
    return np.column_stack(
        [weight[:, None] * phi * gamma[:, None], weight[:, None] * outer[:, upper[0], upper[1]]]
    )


def nuisance_errors(result: Any, frame: pd.DataFrame) -> dict[str, float]:
    """:data:`NUISANCE_COLUMNS` of one ``BlipProjection`` fit of nodes 1 and 2 on law N."""
    law_n = laws.LAW_N
    w1, w2, a1 = (frame[c].to_numpy(float) for c in ("W1", "W2", "A1"))
    l2, c1 = frame["L2"].to_numpy(float), frame["C1"].to_numpy(float)
    first, second = (fit.repeats[0] for fit in result.node_fits)
    kept = c1 == 1.0

    outcome = []
    for fit in first.fits.values():
        step = next(step for step in fit.steps if step.time == 2)
        rows = np.asarray(step.at_risk, dtype=bool)
        a1_value, a2_value = (float(value) for value in fit.regimen.values)
        truth = law_n.y(w1[rows], w2[rows], a1_value, l2[rows], a2_value)
        outcome.append((np.asarray(step.initial)[rows] - truth) ** 2)

    # Node 2's sub-panel holds the units retained at node 1, in frame order, with baseline
    # columns (W1, W2, L2, A1).
    data = result.node_fits[1].data
    sub = dict(zip(data.baseline_names, np.asarray(data.baseline, dtype=float).T, strict=True))
    arms = {}
    for fit in second.fits.values():
        (a2_value,) = (float(value) for value in fit.regimen.values)
        step = next(step for step in fit.steps if step.time == 1)
        truth = law_n.y(sub["W1"], sub["W2"], sub["A1"], sub["L2"], a2_value)
        arms[a2_value] = _rmse(step.initial, truth)

    prefix = result.prefix_fits[1]
    initial = np.asarray(prefix.initial[0], dtype=float)
    target = stage_b_target(w1, w2, a1)
    return {
        "rmse_g1_n1": _rmse(first.mechanism.treatment_observed[0][:, 1], law_n.a1(w1, w2)),
        "rmse_g2_n1": _rmse(
            first.mechanism.treatment_observed[1][kept, 1],
            law_n.a2(w1[kept], w2[kept], a1[kept], l2[kept]),
        ),
        "rmse_retention_n1": _rmse(result.retention.factors[:, 0], law_n.c1(w1, w2, a1)),
        "rmse_outcome_n1_a0": float(np.sqrt(np.mean(np.concatenate(outcome)))),
        "rmse_g2_n2": _rmse(
            second.mechanism.treatment_observed[0][:, 1],
            law_n.a2(sub["W1"], sub["W2"], sub["A1"], sub["L2"]),
        ),
        "rmse_outcome_n2_a1": arms[1.0],
        "rmse_outcome_n2_a0": arms[0.0],
        "rmse_stage_b_n2_b": _rmse(initial[:, :3], target[:, :3]),
        "rmse_stage_b_n2_m": _rmse(initial[:, 3:], target[:, 3:]),
    }


def _law_n_grams() -> dict[int, np.ndarray]:
    r"""Law N's weighted Gram matrices :math:`E[w\phi_t\phi_t^\top]`, by quadrature."""
    law_n = laws.LAW_N
    x, wq = np.polynomial.legendre.leggauss(64)
    mass_w1 = wq / 2.0
    grams = {1: np.zeros((2, 2)), 2: np.zeros((3, 3))}
    for w2 in (0.0, 1.0):
        grams[1] += 0.5 * law_n.weight(w2) * np.outer([1.0, w2], [1.0, w2])
        for a1, l2 in ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)):
            pa = law_n.a1(x, w2) if a1 else 1.0 - law_n.a1(x, w2)
            pl = law_n.l2(x, w2, a1) if l2 else 1.0 - law_n.l2(x, w2, a1)
            mass = float((mass_w1 * 0.5 * pa * pl).sum()) * law_n.weight(w2)
            grams[2] += mass * np.outer([1.0, l2, a1], [1.0, l2, a1])
    return grams


def _law_n_positivity() -> float:
    """The smallest product of the regimen's probabilities along a history of law N."""
    law_n = laws.LAW_N
    w1 = np.linspace(-1.0, 1.0, 2_001)
    g1 = min(float(np.min(np.minimum(law_n.a1(w1, w2), 1 - law_n.a1(w1, w2)))) for w2 in (0, 1))
    retention = min(float(np.min(law_n.c1(w1, w2, a1))) for w2 in (0, 1) for a1 in (0, 1))
    g2 = min(
        float(np.min(np.minimum(law_n.a2(w1, w2, a1, l2), 1 - law_n.a2(w1, w2, a1, l2))))
        for w2 in (0, 1)
        for a1 in (0, 1)
        for l2 in (0, 1)
    )
    return g1 * retention * g2


def learned_bound(smoke_table: pd.DataFrame) -> dict[str, Any]:
    r"""Rev 6.1's computed bound, restored as a design check (review M3), from N-sl smoke fits.

    For coefficient :math:`k` of node :math:`t` the TMLE's second-order remainder is
    :math:`e_k^\top M_t^{-1} E[w\phi_t\,h_t]`, with :math:`M_t` the weighted Gram matrix and
    :math:`h_t` a sum of products of one regression's error and one mechanism's error over the
    regimen's probabilities.  Cauchy-Schwarz bounds it by

    .. math::

        B_k = \frac{2\,\lVert e_k^\top M_t^{-1}\rVert_2\,\sqrt{p_t}\,\max w\;E_t}
              {\min(g_1\pi g_2)\;\overline{SE}_k},

    in units of the coefficient's SD (its mean reported SE over the fits), with every
    :math:`|\phi_j| \le 1`.  The product :math:`E_t` reads the errors of node :math:`t`'s own
    fit (:data:`NUISANCE_COLUMNS`, means over the smoke's fits):

    - node 1: :math:`\lVert\hat Q_{1}-Q_{1}\rVert(\lVert\hat g_1-g_1\rVert +
      \lVert\hat g_2-g_2\rVert + \lVert\hat\pi-\pi\rVert)`, node 1's time-2 regression
      against node 1's mechanisms and the retention;
    - node 2: :math:`\lVert\hat Q_{2}-Q_{2}\rVert\,\lVert\hat g_2-g_2\rVert +
      \lVert\hat R_{b}-R_{b}\rVert\,\lVert\hat\pi-\pi\rVert`, node 2's outcome regression
      (both arms, root mean square) against its own mechanism, plus stage B's ``b`` part
      against the retention.

    A conservative bound: the check holds when every :math:`B_k` is below the 0.10 SD bias
    margin, and a larger one says only that the bound cannot vouch for the rate regime, which
    the per-replicate nuisance columns then read.
    """
    fits = smoke_table.loc[(smoke_table["fit"] == "n_sl") & (smoke_table["error"].fillna("") == "")]
    errors = {column: float(fits[column].mean()) for column in NUISANCE_COLUMNS}
    grams = _law_n_grams()
    floor = _law_n_positivity()
    outcome_n2 = float(
        np.sqrt((errors["rmse_outcome_n2_a1"] ** 2 + errors["rmse_outcome_n2_a0"] ** 2) / 2.0)
    )
    products = {
        1: errors["rmse_outcome_n1_a0"]
        * (errors["rmse_g1_n1"] + errors["rmse_g2_n1"] + errors["rmse_retention_n1"]),
        2: outcome_n2 * errors["rmse_g2_n2"]
        + errors["rmse_stage_b_n2_b"] * errors["rmse_retention_n1"],
    }
    bounds = {}
    names = laws.LAW_N.names()
    for index, name in enumerate(names):
        node = 1 if index < 2 else 2
        row = index if node == 1 else index - 2
        inverse = np.linalg.inv(grams[node])[row]
        se = float(fits[f"se:{name}"].mean())
        bounds[name] = float(
            2.0
            * np.linalg.norm(inverse)
            * np.sqrt(grams[node].shape[0])
            * 1.5
            * products[node]
            / floor
            / se
        )
    return {
        "fits": len(fits),
        "booster": BOOSTER,
        "learned_folds": LEARNED_FOLDS,
        "seconds_per_fit": float(fits["seconds"].mean()),
        "nuisance_rmse": errors,
        "positivity_floor": floor,
        "mean_se": {name: float(fits[f"se:{name}"].mean()) for name in names},
        "bound_sd": bounds,
        "margin_sd": float(sizing.MARGINS.standardized_bias),
        "holds": bool(max(bounds.values()) < sizing.MARGINS.standardized_bias),
    }


# ---------------------------------------------------------------------------------- variants


@contextlib.contextmanager
def _patched(
    module: ModuleType, owner: Any, name: str, edits: Sequence[tuple[str, str]]
) -> Iterator[None]:
    """``owner.name`` replaced by its own source after ``edits``, for the ``with`` block.

    The study's analogue of ``tests/unit/_source_mutation.mutate``: each ``old`` anchor must
    occur once, so a drifted anchor fails loudly instead of fitting the shipped estimator.
    """
    original = getattr(owner, name)
    source = inspect.getsource(original)
    for old, new in edits:
        count = source.count(old)
        if count != 1:
            raise RuntimeError(f"the variant anchor occurs {count} times in {name}: {old!r}")
        source = source.replace(old, new)
    namespace: dict[str, Any] = {}
    code = compile(
        "from __future__ import annotations\n" + textwrap.dedent(source),
        f"<variant {name}>",
        "exec",
    )
    exec(code, vars(module), namespace)
    setattr(owner, name, namespace[name])
    try:
        yield
    finally:
        setattr(owner, name, original)


@contextlib.contextmanager
def _set(owner: Any, name: str, value: Any) -> Iterator[None]:
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


@contextlib.contextmanager
def variant(name: str | None) -> Iterator[None]:
    """The study-only variant ``name`` of the shipped estimator, for one fit.

    ``later_dropped`` (C-later, M4): the curve keeps the node-:math:`t` term of each cell and
    drops every later residual.  ``complete_case`` (C-pre, M9): no node is read as censored
    before it, so stage B is replaced by the sub-panel means with no inverse retention.
    ``features_only`` (C-V, M3): stage A's baseline is the node's features, not :math:`H_t`.
    ``untargeted`` (C-untargeted): every node of every sub-panel's pass carries its initial
    regression forward with no fluctuation, so the coefficients project the initial plug-in
    :math:`\bar Q_n` (the curve is still formed, around the untargeted values).
    """
    if name is None:
        yield
        return
    from cleverly.longitudinal import blip, estimator, msm

    stack = contextlib.ExitStack()
    with stack:
        if name == "later_dropped":
            stack.enter_context(
                _patched(msm, msm, "cell_terms", [("for step in cell),", "for step in cell[:1]),")])
            )
            stack.enter_context(_set(blip, "cell_terms", msm.cell_terms))
            # The leverage correction builds the curve from the fit's own steps, which hold
            # every node, so the control reports the first-order curve.
            stack.enter_context(_set(blip, "_corrected", lambda *args, **settings: ()))
        elif name == "complete_case":
            stack.enter_context(_set(blip, "_censored_before", lambda data, time: False))
        elif name == "features_only":
            stack.enter_context(
                _patched(
                    blip,
                    blip.BlipProjection,
                    "_node_estimator",
                    [
                        (
                            "        sub, rows = data.from_node(node.time)\n",
                            "        sub, rows = data.from_node(node.time)\n"
                            "        sub = replace(sub, baseline=np.array(phi[:, 1:], dtype=float),"
                            " baseline_names=tuple(node.features[1:]))\n",
                        )
                    ],
                )
            )
        elif name == "untargeted":
            stack.enter_context(
                _patched(
                    msm,
                    msm,
                    "fit_regimens_msm",
                    [
                        (
                            "targeted = np.split(fluctuation.targeted.arms[_REGIMEN_ARM], len(live))",
                            "targeted = [prepared[k].initial for k in live]",
                        )
                    ],
                )
            )
            stack.enter_context(_set(estimator, "fit_regimens_msm", msm.fit_regimens_msm))
        else:
            raise KeyError(f"no variant {name!r}")
        yield


def StageBLearner(stage_b: Any) -> Any:
    """A ``BlipProjection`` whose stage-B regressions alone fit ``stage_b`` (cell D-R).

    ``pseudo_learner`` fits both stage A's earlier regressions and stage B's components, so a
    wrong stage B with a right stage A needs the stage's own learner: this subclass resolves
    ``stage_b`` inside :meth:`_prefix_stage` and leaves every other fit as declared.
    """
    from cleverly.longitudinal import BlipProjection

    class _StageB(BlipProjection):
        def _prefix_stage(self, *args: Any, **kwargs: Any) -> Any:
            declared = self.pseudo_learner
            self.pseudo_learner = stage_b
            try:
                return super()._prefix_stage(*args, **kwargs)
            finally:
                self.pseudo_learner = declared

    return _StageB


# ------------------------------------------------------------------------------------- fits


@dataclass(frozen=True)
class Fit:
    """One fit a scene runs on each draw: a ``BlipProjection`` or a ``StructuralNestedMean``."""

    name: str
    learners: str = "saturated"
    nodes: tuple[int, ...] | None = None
    n_folds: int = N_FOLDS
    variant: str | None = None
    #: D-R: stage B alone fits the intercept-only :class:`Constant`.
    stage_b: bool = False
    structural: bool = False


FITS: dict[str, Fit] = {
    fit.name: fit
    for fit in (
        Fit("p_cf"),
        Fit("p_is", n_folds=1),
        Fit("q_cf"),
        Fit("k_cf"),
        Fit("s_cf"),
        Fit("v_cf"),
        Fit("n_sl", learners="learned"),
        Fit("d_q", learners="wrong_q"),
        Fit("d_g", learners="wrong_g"),
        Fit("d_pi", learners="wrong_pi", nodes=(2, 3)),
        Fit("d_r", nodes=(2, 3), stage_b=True),
        Fit("c_later", variant="later_dropped"),
        Fit("c_pre", nodes=(2,), variant="complete_case"),
        Fit("c_v", nodes=(2,), variant="features_only"),
        Fit("c_untargeted", learners="wrong_q", nodes=(2,), variant="untargeted"),
        Fit("snm_s", structural=True),
        Fit("snm_p0", structural=True),
        Fit("p0_paired", nodes=(2,)),
    )
}


def _weights(law_name: str) -> Callable[[int, Any], np.ndarray]:
    column = "W2" if law_name == "N" else "W"

    def weight(node: int, frame: Any) -> np.ndarray:
        del node
        return 1.0 + WEIGHT_SLOPE * np.asarray(frame[column], dtype=float)

    return weight


def _columns(law_name: str) -> dict[str, Any]:
    if law_name == "N":
        return laws.LAW_N.fit_columns()
    from tests import discrete_law_blip as finite

    return finite.fit_columns(laws.law(law_name))


def _features(law_name: str) -> dict[int, list[Any]]:
    if law_name == "N":
        return laws.LAW_N.frame_features()
    from tests import discrete_law_blip as finite

    return finite.frame_features(laws.law(law_name))


def run_fit(fit: Fit, law_name: str, frame: pd.DataFrame, seed: int) -> Any:
    """Fit ``fit`` on one draw of ``law_name``, with ``seed`` for its folds and learners."""
    from cleverly.longitudinal import BlipProjection, StructuralNestedMean

    columns = _columns(law_name)
    features = _features(law_name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if fit.structural:
            structural = StructuralNestedMean(
                blip_features=features,
                outcome_learner=_saturated_outcome(),
                treatment_learner=_mechanism(),
                n_folds=fit.n_folds,
                simultaneous=False,
                random_state=seed,
            )
            return structural.fit(
                frame,
                outcome=columns["outcome"],
                treatment=columns["treatment"],
                baseline=columns["baseline"],
                time_varying=columns["time_varying"],
            )
        nodes = sorted(features) if fit.nodes is None else list(fit.nodes)
        options: dict[str, Any] = {
            "features": {node: features[node] for node in nodes},
            "weights": _weights(law_name),
            "weights_kind": "known",
            "n_folds": LEARNED_FOLDS if fit.learners == "learned" else fit.n_folds,
            "simultaneous": False,
            "random_state": seed,
            **LEARNERS[fit.learners](),
        }
        if law_name == "V":
            options["horizons"] = list(laws.law("V").horizons)
        cls: Any = BlipProjection
        if fit.stage_b:
            cls = StageBLearner(Constant())
        with variant(fit.variant):
            return cls(nodes, **options).fit(frame, **columns)


# ------------------------------------------------------------------------------------ scenes


@dataclass(frozen=True)
class Scene:
    """One sample stream: a law, a size, a replicate count and the fits each draw runs."""

    name: str
    law: str
    n: int
    replicates: int
    fits: tuple[str, ...]
    #: The plan's cell label (5.3).
    label: str
    reporting: bool = False
    #: The scene whose draws and folds seed this one reads; ``None`` is its own.  SNM-S reads
    #: S-cf's draws and SNM-P0's paired fit reads SNM-P0's, each in a key of its own, so a
    #: failed ``StructuralNestedMean`` fit costs no gated row (review minor 3).
    stream: str | None = None

    @property
    def source(self) -> str:
        return self.name if self.stream is None else self.stream


SCENES: dict[str, Scene] = {
    scene.name: scene
    for scene in (
        Scene("p_cf", "P", N, R_CAL, ("p_cf",), "P-cf"),
        Scene("p_is", "P", N, R_CAL, ("p_is",), "P-is"),
        Scene("q_cf", "Q", N_LARGE, R_CAL, ("q_cf",), "Q-cf"),
        Scene("k_cf", "K", N, R_CAL, ("k_cf",), "K-cf"),
        Scene("s_cf", "S", N, R_CAL, ("s_cf",), "S-cf"),
        Scene("snm_s", "S", N, R_CAL, ("snm_s", "s_cf"), "SNM-S", stream="s_cf"),
        Scene("v_cf", "V", N_LARGE, R_CAL, ("v_cf",), "V-cf"),
        Scene("n_sl", "N", N, R_CAL, ("n_sl",), "N-sl"),
        Scene("d_q", "P", N, R_ROBUST, ("d_q",), "D-Q"),
        Scene("d_g", "P", N, R_ROBUST, ("d_g",), "D-g"),
        Scene("d_pi", "Q", N, R_ROBUST, ("d_pi",), "D-pi"),
        Scene("d_r", "Q", N, R_ROBUST, ("d_r",), "D-R"),
        Scene("c_later", "P", N, R_CONTROL, ("c_later",), "C-later"),
        Scene("c_pre", "Q", N, R_CONTROL, ("c_pre",), "C-pre"),
        Scene("c_v", "P", N, R_CONTROL, ("c_v",), "C-V"),
        Scene("c_untargeted", "P", N, R_UNTARGETED, ("c_untargeted",), "C-untargeted"),
        Scene("snm_p0", "P0", N, R_SNM_P0, ("snm_p0",), "SNM-P0"),
        Scene("p0_paired", "P0", N, R_SNM_P0, ("p0_paired",), "SNM-P0 paired", stream="snm_p0"),
        Scene("l_1000", "N", 1_000, R_LADDER, ("n_sl",), "L-1000", reporting=True),
        Scene("l_2000", "N", 2_000, R_LADDER, ("n_sl",), "L-2000", reporting=True),
    )
}

#: The calibration scenes, in the order of :data:`sizing.CALIBRATION_ROWS`.
CALIBRATION_SCENES = tuple(sizing.CALIBRATION_ROWS)


# ----------------------------------------------------------------------------------- readers

#: The shipped calibration family: the 99% SE-ratio interval in [0.93, 1.07] and the exact
#: coverage interval in [0.92, 0.98] (``calibration_verdicts``).  C-later's rows are its
#: ``term_dropped_control`` kind, whose SE-ratio interval must fall below the band.
CALIBRATION = "interval_calibration"
#: The shipped joint family (``simultaneous.FAMILY``): one Wald row per calibration cell.
JOINT = "simultaneous_coverage"
#: The shipped union-model family: bias equivalent within 0.10 SD and the SE ratio in (0.1, 10).
ROBUSTNESS = "double_robustness"
#: Bias read by role (``bias_role_verdicts``): the bias controls beyond the margin, SNM-P0's
#: paired ``BlipProjection`` rows inside it.
BIAS = "bias"
#: ``StructuralNestedMean`` against the projection: reported, no verdict.
RELATED = "structural_comparison"
#: C-later's kind in :data:`CALIBRATION` (``property_verdicts.SE_CONTROL_SIDES``).
CURVE_CONTROL = "term_dropped_control"
#: The scene the ladder record reads in its property phase; L-1000 is its primary.
LADDER_SCENES = ("l_2000",)


@dataclass(frozen=True)
class Reader:
    """One row of one property cell: ``family/cell``, the scene and fit it reads, the key."""

    family: str
    cell: str
    role: str
    scene: str
    fit: str
    #: The coefficient names the row reads: one, or every coefficient of a joint Wald row.
    keys: tuple[str, ...]
    kind: Literal["estimate", "wald", "paired"] = "estimate"
    #: The estimand whose truth the row reads, when it differs from ``keys[0]``.
    truth_of: str | None = None


def label_of(key: str) -> str:
    """A cell label from a coefficient name: ``blip_projection[A2:1.0:L2 @ t=3]`` -> ``a2_1_l2_t3``."""
    inner = key[key.index("[") + 1 : -1]
    inner = inner.replace(" @ t=", ":t").replace("1.0", "1").replace("2.0", "2")
    return "_".join(part for part in inner.replace(":", "_").lower().split("_") if part)


def keys_of(scene: str, nodes: Sequence[int] | None = None) -> tuple[str, ...]:
    law_name = SCENES[scene].law
    if law_name == "N":
        names = laws.LAW_N.names()
        if nodes is None:
            return tuple(names)
        return tuple(k for k in names if int(k.split("[A")[1][0]) in nodes)
    return tuple(laws.finite_names(law_name, None if nodes is None else tuple(nodes)))


def _structural_key(key: str) -> str:
    return key.replace("blip_projection[", "blip[")


#: The robustness rows whose both-wrong limit misses the truth by at least 0.3 SD at
#: n = 4,000: Q and g both intercept-only move node 2's intercept by -0.67 SD (its L2 and A1
#: rows 0.27 and 0.18, node 1's 0.01 and 0.11); pi and R both intercept-only move node 2's
#: intercept and A1 by -0.64 and +0.59 SD (its L2 row 0.03, node 3's 0.00 and 0.05).
WITNESSED: dict[str, frozenset[str]] = {
    "d_q": frozenset({"blip_projection[A2:1.0:intercept]"}),
    "d_g": frozenset({"blip_projection[A2:1.0:intercept]"}),
    "d_pi": frozenset({"blip_projection[A2:1.0:intercept]", "blip_projection[A2:1.0:A1]"}),
    "d_r": frozenset({"blip_projection[A2:1.0:intercept]", "blip_projection[A2:1.0:A1]"}),
}


#: The calibration cells read as reporting rows, with the reason (review M1, decided
#: 2026-11-30 on the extended pilot).  P-is's in-sample curve reads its SE 3.0-3.5% below
#: P-cf's on the same draw (2,000 extpilot draws; every draw's ratio in [0.951, 0.977]) while
#: the two estimates share their SD (ratio 0.993-0.998, correlation 0.997): the in-sample
#: ``CellMeans`` residuals are shrunk by the observation's own weight in its history cell.
#: Its rows and joint row are published with no verdict, and G66.end_of_study's in-sample
#: configuration ships ``experimental`` with this reason.  The library's in-sample curve is
#: not changed; a corrected curve would need its own theory, tests and fresh pilot streams.
REPORTING_CALIBRATION: dict[str, str] = {
    "p_is": (
        "the in-sample influence-curve variance is 3.0-3.5% below the cross-fitted one on the "
        "same draw at n = 4,000 (own-observation shrinkage of the saturated fit's residuals): "
        "SE ratio 0.948-0.962, joint Wald coverage 0.9245 on 2,000 extended-pilot draws"
    ),
}


def _readers() -> list[Reader]:
    out: list[Reader] = []
    for scene in CALIBRATION_SCENES:
        keys = keys_of(scene)
        role = "diagnostic" if scene in REPORTING_CALIBRATION else "positive"
        out.extend(
            Reader(CALIBRATION, f"{label_of(k)}__{scene}", role, scene, scene, (k,)) for k in keys
        )
        out.append(Reader(JOINT, f"{scene}__joint_wald", role, scene, scene, keys, "wald"))
    # A robustness row is evidence only where both nuisances wrong move its limit by at least
    # 0.3 SD (review M2; the design test computes each gap).  Every other D-* row is a bias
    # check: the same 0.10 SD equivalence, read in the bias family without the union band.
    for scene, nodes in (("d_q", None), ("d_g", None), ("d_pi", (2, 3)), ("d_r", (2, 3))):
        for k in keys_of(scene, nodes):
            family = ROBUSTNESS if k in WITNESSED[scene] else BIAS
            out.append(Reader(family, f"{label_of(k)}__{scene}", "positive", scene, scene, (k,)))
    out.extend(
        Reader(
            CALIBRATION,
            f"{label_of(k)}__c_later__{CURVE_CONTROL}",
            "control",
            "c_later",
            "c_later",
            (k,),
        )
        for k in keys_of("c_later", (2,))
    )
    pre = keys_of("c_pre", (2,))
    out.extend(
        Reader(BIAS, f"{label_of(k)}__c_pre", "control", "c_pre", "c_pre", (k,))
        for k in (pre[0], pre[2])
    )
    # A control row is read alone, so a bias control declares only the rows whose exact limit
    # clears the margin with power 0.99 at its R (the design test computes each).
    for scene, rows in (("c_v", (0,)), ("c_untargeted", (0, 1, 2))):
        node2 = keys_of(scene, (2,))
        out.extend(
            Reader(BIAS, f"{label_of(node2[row])}__{scene}", "control", scene, scene, (node2[row],))
            for row in rows
        )
    # SNM-S: calibration of StructuralNestedMean on its own model, and its paired difference
    # to BlipProjection; both related, not gates of this row (plan 5.5).
    for k in keys_of("s_cf"):
        out.append(
            Reader(
                CALIBRATION,
                f"{label_of(k)}__snm_s",
                "diagnostic",
                "snm_s",
                "snm_s",
                (_structural_key(k),),
                truth_of=k,
            )
        )
        out.append(
            Reader(
                RELATED,
                f"{label_of(k)}__snm_s_paired",
                "diagnostic",
                "snm_s",
                "snm_s",
                (_structural_key(k), k),
                "paired",
                truth_of=k,
            )
        )
    p0 = keys_of("snm_p0", (2,))
    for k in p0:
        out.append(
            Reader(
                RELATED,
                f"{label_of(k)}__snm_p0",
                "diagnostic",
                "snm_p0",
                "snm_p0",
                (_structural_key(k),),
                truth_of=_structural_key(k),
            )
        )
        out.append(
            Reader(BIAS, f"{label_of(k)}__p0_paired", "positive", "p0_paired", "p0_paired", (k,))
        )
    return out


def _ladder_readers() -> list[Reader]:
    return [
        Reader(CALIBRATION, f"{label_of(k)}__{scene}", "diagnostic", scene, "n_sl", (k,))
        for scene in LADDER_SCENES
        for k in keys_of(scene)
    ]


#: The rows of this record.
READERS: tuple[Reader, ...] = tuple(_readers())
#: The rows of the ladder's record (:mod:`tests.studies.blip_projection_ladder`).
LADDER_READERS: tuple[Reader, ...] = tuple(_ladder_readers())


def property_cells(readers: Sequence[Reader] = READERS) -> dict[str, tuple[str, ...]]:
    """The cells the property summary must contain, by family."""
    cells: dict[str, list[str]] = {}
    for reader in readers:
        names = cells.setdefault(reader.family, [])
        if reader.cell not in names:
            names.append(reader.cell)
    return {family: tuple(names) for family, names in cells.items()}


PROPERTY_CELLS = property_cells()


# ------------------------------------------------------------------------------------ truths


def scene_truths(scene: str) -> dict[str, float]:
    """Every truth a scene's rows read: the projection, and on P0 the structural limit."""
    law_name = SCENES[scene].law
    out = dict(laws.truths(law_name))
    if scene in ("snm_p0", "p0_paired"):
        out.update(laws.structural_truths("P0", 2))
    return out


def reader_truth(reader: Reader) -> float:
    """The truth of one row; a joint Wald row reads its statistic against zero, and a paired
    row the difference of two fits on one draw against zero."""
    if reader.kind in ("wald", "paired"):
        return 0.0
    return float(scene_truths(reader.scene)[reader.truth_of or reader.keys[0]])


# ----------------------------------------------------------------------------- seed streams


def sample_seed(
    scene: str, replicate: int, stage: str = "property", record: StudyRecord | None = None
) -> int:
    """The draw of ``scene``'s replicate at ``stage`` (``property``, ``pilot``, ``extpilot``).

    ``record`` is the record whose streams the scene draws: this study's by default, the
    ladder's for its cells.
    """
    source = SCENES[scene].source if scene in SCENES else scene
    return stream_seed(STUDY if record is None else record, f"{stage}_sample", source, replicate)


def fit_seed(
    scene: str, replicate: int, stage: str = "property", record: StudyRecord | None = None
) -> int:
    """The folds and learner seed of ``scene``'s replicate at ``stage``."""
    source = SCENES[scene].source if scene in SCENES else scene
    return stream_seed(STUDY if record is None else record, f"{stage}_fit", source, replicate)


STAGES = ("property", "pilot", "extpilot", "smoke")


def draw(
    scene: str, replicate: int, stage: str = "property", record: StudyRecord | None = None
) -> pd.DataFrame:
    spec = SCENES[scene]
    return laws.draw(spec.law, spec.n, sample_seed(scene, replicate, stage, record))


# ------------------------------------------------------------------------------- declaration


class DeclaredLaw:
    """The law a declared cell reads, with its exact truths."""

    def __init__(self, scene: str) -> None:
        self.scene = scene
        self.name = f"blip_projection__{scene}"

    def truth(self) -> dict[str, float]:
        return scene_truths(self.scene)


@dataclass(frozen=True)
class WaldLaw:
    """A joint Wald cell's law: its rows record :math:`T` against zero (plan 5.4)."""

    label: str

    @property
    def name(self) -> str:
        return f"{self.label}__joint_wald"

    def truth(self) -> dict[str, float]:
        return {"wald": 0.0}


@dataclass(frozen=True)
class PairedLaw:
    """A paired difference's law: its rows record the difference of two fits against zero."""

    scene: str

    @property
    def name(self) -> str:
        return f"blip_projection__{self.scene}"

    def truth(self) -> dict[str, float]:
        return dict.fromkeys(scene_truths(self.scene), 0.0)


def declared_cells(
    readers: Sequence[Reader] | None = None, record: StudyRecord | None = None
) -> tuple[PropertyCell, ...]:
    """Every sampled cell of ``readers`` (this record's by default), with its role and size."""
    out = []
    for reader in READERS if readers is None else readers:
        scene = SCENES[reader.scene]
        wald = reader.kind == "wald"
        out.append(
            PropertyCell(
                property=reader.family,
                cell=reader.cell,
                dgp=(
                    WaldLaw(reader.scene)
                    if wald
                    else PairedLaw(reader.scene)
                    if reader.kind == "paired"
                    else DeclaredLaw(reader.scene)
                ),
                outcome_learner=lambda: None,
                treatment_learner=lambda: None,
                n=scene.n,
                replicates=scene.replicates,
                seed=sample_seed(reader.scene, 0, record=record),
                role=reader.role,
                estimand="wald" if wald else (reader.truth_of or reader.keys[0]),
            )
        )
    return tuple(out)


#: The reading of a red row, declared before any run (plan 5.5 and ``guide/studies.md``).
RED_READING: dict[str, str] = {
    "calibration": (
        "a red calibration row is a finite-sample red only when the 99% interval of its SE "
        "ratio contains 1, the upper end of its exact coverage interval is at or above 0.95, "
        "and the diagnosis finds no defect; it then goes to reporting with an owner. No "
        "conservative reading is declared unless the pilots place a departure on the "
        "conservative side with no defect found, and then for every calibration cell alike"
    ),
    "in_sample": (
        "P-is is a reporting cell (REPORTING_CALIBRATION): its in-sample SE is confirmed "
        "3.0-3.5% below the cross-fitted SE of the same draw, so its rows publish their "
        "intervals with no verdict and G66.end_of_study's in-sample configuration reads "
        "experimental with that reason"
    ),
    "joint_wald": (
        "a red joint Wald row stays red and gating whatever the cell's SE-ratio rows read: it "
        "is the only test of the off-diagonal covariance. It is diagnosed with the cell's "
        "empirical and mean reported correlation matrices and the Wald size recomputed with "
        "the empirical SDs and the reported correlations; a uniform-scale reading is allowed "
        "only when the two matrices agree within Monte Carlo error and the recomputed size is "
        "nominal"
    ),
    "robustness": (
        "a red double-robustness row is a defect suspect: the 99% interval of its "
        "standardized bias must lie inside +-0.10 SD"
    ),
    "control": (
        "a must-fail control that passes is a design defect: the study does not register "
        "until it is diagnosed"
    ),
    "related": (
        "a red SNM-S row is a finding about StructuralNestedMean, routed to its owner and not "
        "a gate of this row; the SNM-P0 structural rows are descriptive"
    ),
    "learned": (
        "a red N-sl row is read as every calibration row; the study Super Learner certifies no "
        "learner, so a miss is read against the rate condition of plan 2.6 and diagnosed, and "
        "the adaptive claim reads experimental until it is resolved. Each replicate's "
        "nuisance RMSEs against law N's exact conditionals are read beside it, so a learner "
        "miss is told apart from an estimator defect. The ladder is reporting"
    ),
    "bias": (
        "a red positive bias row (a D-* row without a both-wrong witness, or SNM-P0's paired "
        "BlipProjection rows) is a defect suspect read as a red robustness row"
    ),
    "stops": (
        "the pilot path of plan 5.4 is fixed: a stop at step 3 or 4 exits by a code fix (pilots "
        "rerun on fresh streams) or a design change under a fresh declaration, never by "
        "raising R"
    ),
}

# ------------------------------------------------------------------------------------ record

PRIMARY_SCENARIO = "p_crossfit"

STUDY = StudyRecord(
    name="Longitudinal blip projection",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "blip_projection",
    document="docs/technical-reference/method-evidence/blip-projection.md",
    anchor="longitudinal-blip-projection",
    scenarios={PRIMARY_SCENARIO: keys_of("p_cf")},
    replicates=PRIMARY_REPLICATES,
    n=N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=sizing.MARGINS,
    implementation=IMPLEMENTATION,
    reference=None,
    calibration_efficiency_ratio=False,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/blip_projection.py",
        "tests/studies/blip_projection_properties.py",
        "tests/studies/blip_projection_laws.py",
        "tests/studies/blip_projection_sizing.py",
        "tests/studies/repeated_sizing.py",
        "tests/studies/point_study_helpers.py",
        "tests/discrete_law_blip.py",
        "src/cleverly/longitudinal/blip.py",
        "src/cleverly/longitudinal/_prefix.py",
        "src/cleverly/longitudinal/_blip_features.py",
        "src/cleverly/longitudinal/msm.py",
        "src/cleverly/longitudinal/sequential.py",
        "src/cleverly/longitudinal/estimator.py",
        "src/cleverly/longitudinal/data.py",
        "src/cleverly/longitudinal/structural.py",
        "src/cleverly/learners/glm.py",
        "src/cleverly/learners/library.py",
        "src/cleverly/learners/super_learner.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/simultaneous.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.blip_projection",
    properties_module="tests.studies.blip_projection_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="gated",
)

CONFIGURATION: dict[str, Any] = {
    "estimator": "BlipProjection",
    "n_folds": N_FOLDS,
    "weight": "1 + 0.5 W at every node (law N: 1 + 0.5 W2), weights_kind='known'",
    "simultaneous": False,
    "learners": {
        "saturated": "CellMeans outcome (the weighted mean in each cell of the design: the "
        "saturated fit); main-terms GLM(auto) treatment and censoring (the exact model class); "
        "pseudo_learner falls back to the outcome learner",
        "wrong_q": "D-Q and C-untargeted: intercept-only outcome and sequential regressions",
        "wrong_g": "D-g: intercept-only treatment mechanism at every node",
        "wrong_pi": "D-pi: intercept-only node-1 retention on the (W, A1) design",
        "stage_b": "D-R: intercept-only stage-B regressions",
        "learned": f"N_LEARNERS={N_LEARNERS!r}, LEARNED_FOLDS={LEARNED_FOLDS}, "
        f"BOOSTER={BOOSTER!r}: classify SuperLearner(GLM binomial, SquaresOfContinuous + GLM "
        "binomial interactions=2, booster); regress SuperLearner(GLM gaussian, "
        "SquaresOfContinuous + GLM gaussian interactions=2, cubic spline knots "
        "(-1, -0.5, 0, 0.5, 1) + LinearRegression, booster). The catboost booster: depth 3, "
        "at most 300 trees at learning rate 0.08, early stopping after 30 rounds on a weighted "
        "20% held-out split (stratified for a classifier), best iteration kept, thread_count=1 "
        "for training, prediction uses the backend default; "
        "the hist booster: HistGradientBoosting(max_depth=2, learning_rate=0.05, max_iter=150, "
        "l2_regularization=1.0)",
    },
    "scenes": {
        name: {"law": s.law, "n": s.n, "replicates": s.replicates, "fits": list(s.fits)}
        for name, s in SCENES.items()
    },
    "primary_replicates": PRIMARY_REPLICATES,
    "red_reading": dict(RED_READING),
    "reference": "none: no external implementation targets the blip projection",
}


# ----------------------------------------------------------------------------- primary phase


@dataclass(frozen=True)
class Primary:
    """A record's primary scenario: the scene whose law, size and fit it draws on its own seed.

    The primary draws on ``replicate_seed(record, scenario, r)`` (the record's published seed),
    never on a property stream, and fits the scene's first fit with that seed for its folds.
    """

    record: StudyRecord
    scenario: str
    scene: str

    def keys(self) -> tuple[str, ...]:
        return keys_of(self.scene)

    def truths(self) -> dict[str, float]:
        every = scene_truths(self.scene)
        return {key: float(every[key]) for key in self.keys()}

    def draw_from_seed(
        self, scenario: str, n: int, seed: int
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        if scenario != self.scenario:
            raise KeyError(f"{self.record.slug} has no scenario {scenario!r}")
        return laws.draw(SCENES[self.scene].law, n, seed), self.truths()

    def draw_scenario(
        self, scenario: str, n: int, replicate: int
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        return draw_replicate(self.record, self.draw_from_seed, scenario, n, replicate)

    def draw(self, key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
        scenario, replicate, n = key
        return self.draw_scenario(scenario, n, replicate)

    def fit(
        self, key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
    ) -> list[dict[str, Any]]:
        scenario, replicate, n = key
        frame, truth = drawn
        scene = SCENES[self.scene]
        result = run_fit(
            FITS[scene.fits[0]], scene.law, frame, replicate_seed(self.record, scenario, replicate)
        )
        return primary_rows(
            result=result,
            truth=truth,
            implementation=self.record.implementation,
            scenario=scenario,
            replicate=replicate,
            estimands=self.keys(),
            n=n,
        )

    def draw_and_fit(self, *, replicates: int, n: int, n_jobs: int) -> replication.PhaseResult:
        outcomes = replication.fit_primary(
            [(self.scenario, replicate, n) for replicate in range(replicates)],
            self.fit,
            draw=self.draw,
            n_jobs=n_jobs,
            implementation=self.record.implementation,
            rows_at=None,
            seed_of=lambda key: replicate_seed(self.record, key[0], key[1]),
        )
        estimates = pd.DataFrame([row for rows in outcomes.kept for row in rows])
        return replication.result(outcomes, estimates.loc[:, list(REPLICATE_COLUMNS)])


#: This record's primary: P-cf's fit on law P, on the record's own seed.
PRIMARY = Primary(STUDY, PRIMARY_SCENARIO, "p_cf")


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One draw of the primary scenario with its exact truths."""
    return PRIMARY.draw_from_seed(scenario, n, seed)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Every replication of the primary scenario: P-cf's fit, a draw of law P each."""
    return PRIMARY.draw_and_fit(replicates=replicates, n=n, n_jobs=n_jobs)


def truth_table() -> Mapping[str, Mapping[str, float]]:
    """The declared truth of every primary estimand, by scenario."""
    return {PRIMARY_SCENARIO: PRIMARY.truths()}


# ----------------------------------------------------------------------------- timing smoke


@dataclass
class SmokeRow:
    scene: str
    fit: str
    replicate: int
    seconds: float
    error: str = ""
    worst_z: float = float("nan")
    extra: dict[str, float] = field(default_factory=dict)


def _worst_z(result: Any, scene: str, fit: Fit) -> float:
    """The largest ``|estimate - truth| / SE`` over the fit's coefficients (a sanity check)."""
    from tests.studies.evidence.schema import reported_inference

    truths = scene_truths(scene)
    worst = 0.0
    for name in result:
        key = name if name in truths else None
        if fit.structural:
            key = name.replace("blip[", "blip_projection[")
            if scene == "snm_p0":
                key = name
        if key not in truths:
            continue
        estimate = result[name]
        se, _, _ = reported_inference(estimate)
        worst = max(worst, abs(float(estimate.psi) - truths[key]) / se)
    return worst


def smoke_one(key: tuple[str, str, int]) -> SmokeRow:
    """One fit of one smoke draw, timed in this process."""
    scene_name, fit_name, replicate = key
    scene = SCENES[scene_name]
    frame = draw(scene_name, replicate, "smoke")
    start = time.perf_counter()
    try:
        result = run_fit(FITS[fit_name], scene.law, frame, fit_seed(scene_name, replicate, "smoke"))
    except Exception as error:
        return SmokeRow(scene_name, fit_name, replicate, time.perf_counter() - start, repr(error))
    seconds = time.perf_counter() - start
    extra: dict[str, float] = {}
    if scene.law == "N" and not FITS[fit_name].structural:
        # The learned fits' nuisance errors and reported SEs, which the computed bound of
        # review M3 reads (``tests/studies/blip_projection_pilot/learned-bound.json``).
        from tests.studies.evidence.schema import reported_inference

        extra = nuisance_errors(result, frame)
        extra |= {f"se:{name}": reported_inference(result[name])[0] for name in result}
    return SmokeRow(
        scene_name,
        fit_name,
        replicate,
        seconds,
        "",
        _worst_z(result, scene_name, FITS[fit_name]),
        extra,
    )


def smoke_keys(replicates: int, scenes: Sequence[str] | None = None) -> list[tuple[str, str, int]]:
    chosen = list(SCENES) if scenes is None else list(scenes)
    return [
        (scene, fit, replicate)
        for scene in chosen
        for fit in SCENES[scene].fits
        for replicate in range(replicates)
    ]


def smoke(
    replicates: int = 2, *, jobs: int = 1, scenes: Sequence[str] | None = None
) -> pd.DataFrame:
    """Time ``replicates`` fits of every scene's fits on the disposable ``smoke`` streams.

    Run as ``python -m tests.studies.blip_projection --smoke 2 --jobs 2 --output <dir>`` with
    every thread variable at 1.  Nothing here touches a declared stream.
    """
    keys = smoke_keys(replicates, scenes)
    if jobs <= 1:
        rows = [smoke_one(key) for key in keys]
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(smoke_one, keys))
    return pd.DataFrame(
        [
            {
                "scene": r.scene,
                "fit": r.fit,
                "replicate": r.replicate,
                "seconds": r.seconds,
                "worst_z": r.worst_z,
                "error": r.error,
                **r.extra,
            }
            for r in rows
        ]
    )


def _main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Timing smoke of study blip-projection.")
    parser.add_argument("--smoke", type=int, default=2, help="replicates per scene")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument(
        "--n-learners",
        choices=("default", "study_super_learner"),
        default=None,
        help="price the other N_LEARNERS setting (the smoke only; the declaration is unchanged)",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=None,
        help="price other outer folds for the learned cells (the smoke only)",
    )
    parser.add_argument(
        "--booster",
        choices=("catboost", "hist"),
        default=None,
        help="price the other study Super Learner booster (the smoke only)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(variable) != "1":
            raise SystemExit(f"set {variable}=1 before the smoke")
    if args.n_learners is not None:
        # The pool forks after this, so the workers read the same setting.
        global N_LEARNERS
        N_LEARNERS = args.n_learners
    if args.n_folds is not None:
        global LEARNED_FOLDS
        LEARNED_FOLDS = args.n_folds
    if args.booster is not None:
        global BOOSTER
        BOOSTER = args.booster
    if args.scenes is None or any(SCENES[s].law == "N" for s in args.scenes):
        require_study_extra()
    args.output.mkdir(parents=True, exist_ok=True)
    table = smoke(args.smoke, jobs=args.jobs, scenes=args.scenes)
    table.to_csv(args.output / "smoke.csv", index=False)
    if "n_sl" in set(table["scene"]):
        bound = learned_bound(table)
        (args.output / "learned-bound.json").write_text(
            json.dumps(bound, indent=1) + "\n", encoding="utf-8"
        )
        print(json.dumps(bound, indent=1))
    summary = table.groupby(["scene", "fit"], sort=False).agg(
        seconds=("seconds", "mean"),
        worst_z=("worst_z", "max"),
        errors=("error", lambda e: (e != "").sum()),
    )
    print(summary.to_string())


__all__ = [
    "CONFIGURATION",
    "FITS",
    "LEARNERS",
    "N_LEARNERS",
    "PROPERTY_CELLS",
    "READERS",
    "RED_READING",
    "SCENES",
    "STUDY",
    "declared_cells",
    "draw",
    "draw_and_fit",
    "run_fit",
    "smoke",
    "variant",
]

if __name__ == "__main__":
    _main()
