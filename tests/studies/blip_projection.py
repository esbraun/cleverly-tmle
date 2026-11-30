r"""Declared evidence for :class:`~cleverly.longitudinal.BlipProjection` (X99, plan rev 6.3, 5).

**Status: declared, not run.**  This module declares every scene and cell of plan section 5.3,
the fit each cell runs and the reading of each row; :mod:`tests.studies.blip_projection_properties`
writes the rows, reads the verdicts and runs the pilots, and
``tests/canonical/blip_projection/regenerate.py`` is the declared run.  The study joins
:func:`~tests.studies.evidence.registry.registered` only with its run.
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
``"smoke_*"`` for the timing smoke, so no two stages share a draw.  SNM-S reads the S-cf draws
on purpose: its rows are paired with S-cf's.

========================  ======  =====  ==============================================================
scene                     n       R      fits, rows and reading
========================  ======  =====  ==============================================================
``p_cf``                  4,000   4,400  law P, saturated GLMs, ten folds: 5 coefficients + 1 joint Wald
``p_is``                  4,000   4,400  law P, saturated GLMs, ``n_folds=1``: 5 + 1
``q_cf``                  4,000   4,400  law Q (node-1 censoring, stage B at nodes 2, 3): 7 + 1
``k_cf``                  4,000   4,400  law K (three-level node 2, multinomial): 8 + 1
``s_cf``                  4,000   4,400  law S, the same learners: 7 + 1; and ``snm_s``
``v_cf``                  4,000   4,400  law V (survival, the risk at node 3): 5 + 1
``n_sl``                  4,000   4,400  law N, the study Super Learner, five folds: 5 + 1
``d_q``                   4,000   4,400  law P, main-terms logistic outcome, saturated mechanisms: 5
``d_g``                   4,000   4,400  law P, saturated outcome, treatment logistic on ``W`` alone: 5
``d_pi``                  4,000   4,400  law Q, retention before the node logistic on ``W`` alone: 5
``d_r``                   4,000   4,400  law Q, main-terms linear stage-B regressions: 5
``c_later``               4,000   1,000  law P, the curve without the later-node terms (M4): 3
``c_pre``                 4,000   1,000  law Q, complete-case stage B (M9): 2
``c_v``                   4,000   1,000  law P, stage A on the features alone (M3): 1
``c_untargeted``          4,000   2,000  law P, D-Q learners, no fluctuation at any node: 2
``snm_p0``                4,000   1,000  law P0: ``StructuralNestedMean`` (3, descriptive) and a paired
                                         ``BlipProjection`` (3, primaries)
``l_1000``, ``l_2000``    1,000;  1,000  law N, N-sl's fit: 5 each, the ladder's own record
                          2,000
========================  ======  =====  ==============================================================

**The learned cell.**  N-sl fits rev 6.1's study Super Learner (:func:`study_super_learner`)
for every nuisance with five outer folds (:data:`LEARNED_FOLDS`), as do the ladder's fits.  The
timing smoke priced plan rev 6.2's default library at about 1,070 s a fit at n = 4,000, past
plan 5.6's budget, so the cell takes 5.6's fallback; five folds rather than ten halve its cost
(about 117 s a fit).  It is the adaptive arm of an estimator study: it shows the estimator in the
rate regime and certifies no learner (``guide/decisions.md``, 2026-11-30).  Both choices are
switches (:data:`N_LEARNERS`, :data:`LEARNED_FOLDS`); moving either is a design change under a
fresh declaration.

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
from sklearn.base import BaseEstimator, clone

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
R_CONTROL = 1_000
#: C-untargeted's exact limit is 0.23 and 0.22 SD off on its two declared rows, so it needs
#: 2,000 replicates for each row to clear the 0.10 SD margin with probability 0.99.
R_UNTARGETED = 2_000
R_SNM_P0 = 1_000
R_LADDER = 1_000
PRIMARY_REPLICATES = 1_000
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


def _main_logistic() -> Any:
    from cleverly.learners import GLM

    return GLM(family="binomial")


def _main_linear() -> Any:
    from cleverly.learners import GLM

    return GLM(family="gaussian")


class FirstColumn(BaseEstimator):
    """``base`` on the design's first column only.

    Every mechanism design of these laws starts with the baseline ``W``
    (:meth:`~cleverly.longitudinal.LongitudinalData.history_design`, and a sub-panel's
    baseline :math:`H_t` keeps it first), so this is a mechanism on ``W`` alone: right for
    :math:`A_1 \\mid W` and wrong for every later node, whose law reads :math:`L_t` and the
    earlier arm.
    """

    def __init__(self, base: Any = None) -> None:
        self.base = base

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> FirstColumn:
        self.model_ = clone(self.base).fit(np.asarray(X)[:, :1], y, sample_weight=sample_weight)
        self.classes_ = getattr(self.model_, "classes_", None)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(np.asarray(X)[:, :1]))

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(np.asarray(X)[:, :1]))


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


def study_super_learner() -> dict[str, Any]:
    """Rev 6.1's study Super Learner for law N, the fallback of :data:`N_LEARNERS`.

    For the outcome and the mechanisms: a main-terms GLM, a degree-2 logistic GLM and a
    shallow regularized booster.  For stage B (``pseudo_learner``, which also fits stage A's
    earlier regressions): main-terms and degree-2 regressions, a cubic spline in every column
    (interior knots at -0.5, 0, 0.5) and the same booster as a regressor.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer

    from cleverly.learners import GLM, SuperLearner

    booster = {"max_depth": 2, "learning_rate": 0.05, "max_iter": 150, "l2_regularization": 1.0}
    classify = SuperLearner(
        [
            GLM(family="binomial"),
            GLM(family="binomial", interactions=2),
            HistGradientBoostingClassifier(**booster),
        ]
    )
    regress = SuperLearner(
        [
            GLM(family="gaussian"),
            GLM(family="gaussian", interactions=2),
            make_pipeline(
                SplineTransformer(degree=3, knots=np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0]])),
                LinearRegression(),
            ),
            HistGradientBoostingRegressor(**booster),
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
    "main_q": lambda: {
        "outcome_learner": _main_logistic(),
        "treatment_learner": _mechanism(),
        "censoring_learner": _mechanism(),
    },
    "main_g": lambda: {
        "outcome_learner": _saturated_outcome(),
        "treatment_learner": FirstColumn(_main_logistic()),
        "censoring_learner": _mechanism(),
    },
    "main_pi": lambda: {
        "outcome_learner": _saturated_outcome(),
        "treatment_learner": _mechanism(),
        "censoring_learner": ByWidth(FirstColumn(_main_logistic()), _mechanism()),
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
        elif name == "complete_case":
            stack.enter_context(_set(blip, "_censored_before", lambda data, time: False))
        elif name == "features_only":
            stack.enter_context(
                _patched(
                    blip,
                    blip.BlipProjection,
                    "_fit_node",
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
    stage_b: str | None = None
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
        Fit("d_q", learners="main_q"),
        Fit("d_g", learners="main_g"),
        Fit("d_pi", learners="main_pi", nodes=(2, 3)),
        Fit("d_r", nodes=(2, 3), stage_b="main_linear"),
        Fit("c_later", variant="later_dropped"),
        Fit("c_pre", nodes=(2,), variant="complete_case"),
        Fit("c_v", nodes=(2,), variant="features_only"),
        Fit("c_untargeted", learners="main_q", nodes=(2,), variant="untargeted"),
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
        if fit.stage_b is not None:
            cls = StageBLearner(_main_linear())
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


SCENES: dict[str, Scene] = {
    scene.name: scene
    for scene in (
        Scene("p_cf", "P", N, R_CAL, ("p_cf",), "P-cf"),
        Scene("p_is", "P", N, R_CAL, ("p_is",), "P-is"),
        Scene("q_cf", "Q", N, R_CAL, ("q_cf",), "Q-cf"),
        Scene("k_cf", "K", N, R_CAL, ("k_cf",), "K-cf"),
        Scene("s_cf", "S", N, R_CAL, ("s_cf", "snm_s"), "S-cf"),
        Scene("v_cf", "V", N, R_CAL, ("v_cf",), "V-cf"),
        Scene("n_sl", "N", N, R_CAL, ("n_sl",), "N-sl"),
        Scene("d_q", "P", N, R_ROBUST, ("d_q",), "D-Q"),
        Scene("d_g", "P", N, R_ROBUST, ("d_g",), "D-g"),
        Scene("d_pi", "Q", N, R_ROBUST, ("d_pi",), "D-pi"),
        Scene("d_r", "Q", N, R_ROBUST, ("d_r",), "D-R"),
        Scene("c_later", "P", N, R_CONTROL, ("c_later",), "C-later"),
        Scene("c_pre", "Q", N, R_CONTROL, ("c_pre",), "C-pre"),
        Scene("c_v", "P", N, R_CONTROL, ("c_v",), "C-V"),
        Scene("c_untargeted", "P", N, R_UNTARGETED, ("c_untargeted",), "C-untargeted"),
        Scene("snm_p0", "P0", N, R_SNM_P0, ("snm_p0", "p0_paired"), "SNM-P0"),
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


def _readers() -> list[Reader]:
    out: list[Reader] = []
    for scene in CALIBRATION_SCENES:
        keys = keys_of(scene)
        out.extend(
            Reader(CALIBRATION, f"{label_of(k)}__{scene}", "positive", scene, scene, (k,))
            for k in keys
        )
        out.append(Reader(JOINT, f"{scene}__joint_wald", "positive", scene, scene, keys, "wald"))
    for scene, nodes in (("d_q", None), ("d_g", None), ("d_pi", (2, 3)), ("d_r", (2, 3))):
        out.extend(
            Reader(ROBUSTNESS, f"{label_of(k)}__{scene}", "positive", scene, scene, (k,))
            for k in keys_of(scene, nodes)
        )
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
    for scene, rows in (("c_v", (0,)), ("c_untargeted", (0, 1))):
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
                "s_cf",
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
                "s_cf",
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
            Reader(BIAS, f"{label_of(k)}__p0_paired", "positive", "snm_p0", "p0_paired", (k,))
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
    if scene == "snm_p0":
        out.update(laws.structural_truths("P0", 2))
    return out


def reader_truth(reader: Reader) -> float:
    """The truth of one row; a joint Wald row reads its statistic against zero."""
    if reader.kind == "wald":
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
    return stream_seed(STUDY if record is None else record, f"{stage}_sample", scene, replicate)


def fit_seed(
    scene: str, replicate: int, stage: str = "property", record: StudyRecord | None = None
) -> int:
    """The folds and learner seed of ``scene``'s replicate at ``stage``."""
    return stream_seed(STUDY if record is None else record, f"{stage}_fit", scene, replicate)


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
                dgp=WaldLaw(reader.scene) if wald else DeclaredLaw(reader.scene),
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
        "the adaptive claim reads experimental until it is resolved. The ladder is reporting"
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
    name="Blip projection",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "blip_projection",
    document="docs/technical-reference/method-evidence/blip-projection.md",
    anchor="blip-projection",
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
        "main_q": "main-terms logistic outcome GLM",
        "main_g": "treatment: main-terms logistic on W alone",
        "main_pi": "censoring: main-terms logistic on W alone on the (W, A1) design",
        "stage_b": "D-R: main-terms linear stage-B regressions",
        "learned": f"N_LEARNERS={N_LEARNERS!r}, LEARNED_FOLDS={LEARNED_FOLDS}: "
        "classify SuperLearner(GLM binomial, GLM binomial interactions=2, "
        "HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=150, "
        "l2_regularization=1.0)); regress SuperLearner(GLM gaussian, GLM gaussian "
        "interactions=2, cubic spline knots (-1, -0.5, 0, 0.5, 1) + LinearRegression, "
        "HistGradientBoostingRegressor(same))",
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
    return SmokeRow(
        scene_name, fit_name, replicate, seconds, "", _worst_z(result, scene_name, FITS[fit_name])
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
    args.output.mkdir(parents=True, exist_ok=True)
    table = smoke(args.smoke, jobs=args.jobs, scenes=args.scenes)
    table.to_csv(args.output / "smoke.csv", index=False)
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
