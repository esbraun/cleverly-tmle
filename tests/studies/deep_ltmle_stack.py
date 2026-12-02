r"""Declared evidence for the opt-in improved Deep LTMLE joint fit (roadmap X94 part D, study S-d).

**Status: declared for its pilot; the property run waits on the pilot's sizing.**
:data:`DECLARED_REPLICATES` is ``None`` until :func:`tests.studies.deep_ltmle_stack_pilot.declare`
sets it, and until then a stacked joint fit reads ``experimental``.

**What it validates.**  The stacked initial ``LTMLE(joint_initial="stack")`` with the network
``TDTransformer.full_path_ensemble()`` (full-path targets, five members) as estimator code: that
the stacked cells, their regression targets and fold constants meet the shipped pooled targeting
so that the interval is calibrated and the bias small.  The recursion's library ``S`` is the
harness's choice (:func:`stack_library`), not a certified library; under the study guide's
X129 rule the study validates the construction, not ``S``.

**Law.**  S-c's (:func:`tests.studies.deep_ltmle_crossfit.sample`), its truths and its
``law_q``, at ``n = 2000``, five outer folds, horizons 3 and 5, regimens always and never treat,
six targets per arm.  S-d draws from its own streams (:data:`SEED`, and ``stream_seed`` labels
under its own slug), never S-c's, and the exploration screen's seeds are outside both.

**Arms on each draw** (:data:`ARMS`, :func:`fit_arm`).  Every arm fits the same draw with the
same outer folds.  The arms on one network configuration share its fold networks
(:func:`tests.studies.deep_ltmle_crossfit.shared_networks`): J trains the canonical network and
every other arm the five-member ensemble.

=====  =========  ==========================================================================
arm    role       fit
=====  =========  ==========================================================================
J      reporting  ``TDTransformer()`` at its defaults, network-only initial (S-c's J)
JI     reporting  ``TDTransformer.full_path_ensemble()``, network-only initial
JS     gated      JI with ``joint_initial="stack"`` and ``S`` = :func:`stack_library`
JS0    reporting  JS with the weight fixed at 0: ``S`` alone with the network's mechanism
JSm    reporting  JS with a main-terms ``S`` in the whole history, worse than the network
KS     gated      JS with the true treatment and retention probabilities declared: the
                  remainder is zero whatever the initial, so it witnesses a stacking or
                  stitching error that breaks the regimen form
XS1    control    JS with node ``t + 1``'s stacked initial read as node ``t``'s
XS2    control    JS with each node's weight forced to the candidate of larger held-out risk
XS3    control    JS with each weight chosen against the network's own one-step target
=====  =========  ==========================================================================

Every control is read against JS.  The X wrappers act on :mod:`cleverly.longitudinal.joint`'s
module attributes inside this harness, never in ``src/``.

**Per-draw nuisance readings.**  Each arm's row carries ``q_error``, the RMSE of the arm's own
stitched initial (``result.repeats[0].joint.stitched``) against ``law_q`` on the target's cells
(S-c's pooling), and on a stacked arm ``weight``, the mean network weight over those cells'
nodes.  Network arms also carry the heads' ``g_error`` and ``c_error``.  A learner miss is so
told apart from a construction defect.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

import cleverly.longitudinal.joint as joint_module
from cleverly.longitudinal import LTMLE
from tests.studies import deep_ltmle_crossfit as base
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.fractional_glm import QuasiBinomialGLM

IMPLEMENTATION = "cleverly-deep-ltmle-stack"
SLUG = "deep-ltmle-stack"
SEED = 2026120294
FAILURE_BOUND = 0.01

PRIMARY_N = base.PRIMARY_N
N_FOLDS = base.N_FOLDS
HORIZONS = base.HORIZONS
REGIMENS = base.REGIMENS
REFERENCE = base.REFERENCE
SCENARIO = "deep_ltmle_stack_survival"
TARGETS = base.TARGETS
ESTIMANDS = base.ESTIMANDS
TRUTH = base.TRUTH
COLUMNS = base.COLUMNS
WARNING_COLUMNS = base.WARNING_COLUMNS


@dataclass(frozen=True)
class Arm:
    """One arm: its network, its initial, its ``S`` library, declarations, mutation and role."""

    label: str
    role: str
    network: str
    initial: str = "network"
    library: str | None = None
    declared: bool = False
    weight: float | None = None
    mutation: str | None = None
    description: str = ""
    base: str | None = None


ARMS: dict[str, Arm] = {
    arm.label: arm
    for arm in (
        Arm("J", "reporting", "canonical", description="canonical network, network initial"),
        Arm("JI", "reporting", "ensemble", description="full-path ensemble, network initial"),
        Arm("JS", "gated", "ensemble", "stack", "poly2", description="stacked initial"),
        Arm("JS0", "reporting", "ensemble", "stack", "poly2", weight=0.0, description="S alone"),
        Arm("JSm", "reporting", "ensemble", "stack", "main", description="main-terms S"),
        Arm("KS", "gated", "ensemble", "stack", "poly2", declared=True, description="true g"),
        Arm(
            "XS1",
            "control",
            "ensemble",
            "stack",
            "poly2",
            mutation="shifted_read",
            description="t + 1 stacked initial read as t",
            base="JS",
        ),
        Arm(
            "XS2",
            "control",
            "ensemble",
            "stack",
            "poly2",
            mutation="worse_candidate",
            description="weight forced to the worse candidate",
            base="JS",
        ),
        Arm(
            "XS3",
            "control",
            "ensemble",
            "stack",
            "poly2",
            mutation="one_step_target",
            description="weight chosen against the network's one-step target",
            base="JS",
        ),
    )
}
GATED_ARMS = tuple(label for label, arm in ARMS.items() if arm.role == "gated")
CONTROL_ARMS = tuple(label for label, arm in ARMS.items() if arm.role == "control")
CONTROL_BASE: dict[str, str] = {label: str(ARMS[label].base) for label in CONTROL_ARMS}
#: The arms whose initial is the network's alone, and those with each configuration's heads.
NETWORK_ARMS = {"canonical": "J", "ensemble": "JI"}

#: As S-c: a 400-draw pilot, extended to 1,600 when a gated row fails the plug-in screen.
PILOT_DRAWS = 400
EXTENSION_DRAWS = 1_600
PRIMARY_REPLICATES = 1_000
#: Set by the pilot's declaration; ``None`` until then.
DECLARED_REPLICATES: int | None = None
SHIFT_GATED: dict[tuple[str, str], int] = {}
X_GATED: frozenset[tuple[str, str]] = frozenset()

STUDY = StudyRecord(
    name="stacked Deep LTMLE joint initial",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "deep_ltmle_stack",
    document="docs/technical-reference/method-evidence/deep-ltmle-stack.md",
    anchor="stacked-deep-ltmle-joint-initial",
    scenarios={SCENARIO: ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/deep_ltmle_stack.py",
        "tests/studies/deep_ltmle_stack_pilot.py",
        "tests/studies/deep_ltmle_crossfit.py",
        "tests/studies/deep_ltmle_crossfit_pilot.py",
        "tests/studies/fractional_glm.py",
        "tests/studies/mtp_study_tools.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.deep_ltmle_stack",
    publication_policy="gated",
)

CONFIGURATION = {
    "construction": "deep_ltmle_stacked_initial",
    "outcome_kind": "absorbing_event",
    "cross_fit": True,
    "outer_folds": N_FOLDS,
    "horizons": list(HORIZONS),
    "regimens": list(REGIMENS),
    "arms": {label: arm.description for label, arm in ARMS.items()},
    "network": "TDTransformer.full_path_ensemble() (td_lambda=1.0, n_networks=5)",
    "stack_library": "quasibinomial GLM on a degree-2 basis of (W1, W2, W3, L_t)",
    "variance_method": "ic",
}


# --------------------------------------------------------------------------- the S libraries


def node_and_baseline(x: np.ndarray) -> np.ndarray:
    """The baseline ``W1, W2, W3`` and the node's own covariate ``L_t``.

    An outcome regression at node ``t`` reads ``LongitudinalData.history_names(t)``, which is
    ``W1, W2, W3, L1, ..., Lt`` on this law, so these are the first three and the last column.
    """
    return np.asarray(x)[:, [0, 1, 2, -1]]


def stack_library(name: str) -> Any:
    """The recursion's learner: ``"poly2"``, the declared ``S``; ``"main"``, JSm's.

    ``poly2`` is a quasibinomial GLM on the degree-2 basis of :func:`node_and_baseline`.  The
    exploration screen (plans ``rows/X94/sd-screen.md``) found the same basis over the whole
    history overfits the late nodes.
    """
    if name == "poly2":
        return make_pipeline(
            FunctionTransformer(node_and_baseline),
            PolynomialFeatures(2, include_bias=False),
            StandardScaler(),
            QuasiBinomialGLM(),
        )
    if name == "main":
        return QuasiBinomialGLM()
    raise KeyError(name)


def network(configuration: str) -> Any:
    """The ``TDTransformer`` template of a configuration."""
    from cleverly.learners.torch import TDTransformer

    if configuration == "canonical":
        return TDTransformer()
    if configuration == "ensemble":
        return TDTransformer.full_path_ensemble()
    raise KeyError(configuration)


# ------------------------------------------------------------------------------ the controls


def _shifted_read(stacked: Any, horizon: int) -> Any:
    """XS1: node ``t + 1``'s stacked initial read as node ``t``'s, at nodes ``1 .. k - 1``."""
    initial = dict(stacked.initial)
    for t in range(1, horizon):
        initial[t] = stacked.initial[t + 1]
    return replace(stacked, initial=initial)


@contextlib.contextmanager
def mutated(name: str | None, weight: float | None = None) -> Iterator[None]:
    """One control's mutation of the stack, or JS0's fixed weight, inside the harness only.

    * ``shifted_read`` (XS1) wraps ``stack_cell``'s output (:func:`_shifted_read`).
    * ``worse_candidate`` (XS2) negates the selection risk, so the grid search returns the grid
      point of largest held-out risk: on a loss convex in ``w``, the endpoint of the worse
      candidate.  The record's risks are negated with it.
    * ``one_step_target`` (XS3) makes the common target at node ``t < k`` read the network's
      own node-``t + 1`` initial in place of the stacked one.  The stacked cell's
      ``regression_target`` is composed the same way under it.
    * ``weight`` fixes the grid to that one value (JS0's ``0``).
    """
    saved = {
        name: getattr(joint_module, name)
        for name in ("stack_cell", "_risk", "_pseudo_outcome", "STACK_GRID")
    }
    try:
        if weight is not None:
            joint_module.STACK_GRID = np.array([float(weight)])
        if name == "shifted_read":
            inner = saved["stack_cell"]

            def shifted(data: Any, plan: Any, horizon: int, *args: Any, **kwargs: Any) -> Any:
                stacked, record = inner(data, plan, horizon, *args, **kwargs)
                return _shifted_read(stacked, horizon), record

            joint_module.stack_cell = shifted
        elif name == "worse_candidate":
            risk = saved["_risk"]
            joint_module._risk = lambda *args: -risk(*args)
        elif name == "one_step_target":
            inner = saved["stack_cell"]
            compose = saved["_pseudo_outcome"]

            def one_step(
                data: Any, plan: Any, horizon: int, network: Any, *args: Any, **kwargs: Any
            ) -> Any:
                masks = plan.masks(data)

                def target(data: Any, carried: Any, time: int, cause: Any) -> Any:
                    if time < horizon:
                        carried = np.where(masks.at_risk(time + 1), network.initial[time + 1], 0.5)
                    return compose(data, carried, time, cause)

                joint_module._pseudo_outcome = target
                try:
                    return inner(data, plan, horizon, network, *args, **kwargs)
                finally:
                    joint_module._pseudo_outcome = compose

            joint_module.stack_cell = one_step
        elif name is not None:
            raise KeyError(name)
        yield
    finally:
        for attribute, value in saved.items():
            setattr(joint_module, attribute, value)


# ----------------------------------------------------------------------------------- the fits


def fit_arm(
    label: str,
    frame: pd.DataFrame,
    seed: int,
    *,
    counts: dict[str, int] | None = None,
) -> Any:
    """One arm's fit of ``frame`` with outer folds and network seed from ``seed``.

    Inside :func:`tests.studies.deep_ltmle_crossfit.shared_networks` every arm on one network
    configuration reuses the first one's fold networks.
    """
    arm = ARMS[label]
    data = frame.drop(columns=[*base.TRUE_G, *base.WRONG_G, *base.RETENTION])
    learners = (
        {
            "outcome_learner": stack_library(arm.library),
            "pseudo_learner": stack_library(arm.library),
        }
        if arm.initial == "stack"
        else {}
    )
    estimator = LTMLE(
        REGIMENS,
        reference=REFERENCE,
        horizons=HORIZONS,
        n_folds=N_FOLDS,
        joint_learner=network(arm.network),
        joint_initial=arm.initial,
        random_state=seed,
        **learners,
    )
    declared: dict[str, Any] = {}
    if arm.declared:
        declared["treatment_probabilities"] = frame[base.TRUE_G].to_numpy()
        declared["censoring_probabilities"] = frame[base.RETENTION].to_numpy()
    with warnings.catch_warnings(record=True) as caught, mutated(arm.mutation, arm.weight):
        warnings.simplefilter("always")
        result = estimator.fit(data, **COLUMNS, **declared)
    if counts is not None:
        counts.update(base.warning_counts(caught))
    return result


# ------------------------------------------------------------------------- nuisance readings


def _cells(target: str) -> tuple[list[int], int]:
    """The regimen indices and the horizon index a target pools (S-c's pooling)."""
    horizon = int(target.rsplit("_t", 1)[1])
    labels = list(REGIMENS) if target.startswith("ate") else [target.split("_")[1]]
    return [list(REGIMENS).index(label) for label in labels], HORIZONS.index(horizon)


def initial_errors(result: Any, law: np.ndarray, noise: np.ndarray) -> dict[str, float]:
    """Per target, the RMSE of the arm's stitched initial against ``law_q`` on its cells.

    Each row's Monte Carlo variance is subtracted from its squared error, as in
    :func:`tests.studies.deep_ltmle_crossfit.nuisance_errors`.
    """
    stitched = result.repeats[0].joint.stitched
    q = np.full(law.shape, np.nan)
    for r, regimen in enumerate(REGIMENS):
        for h, horizon in enumerate(HORIZONS):
            cell = stitched[(regimen, horizon)]
            for t in range(1, horizon + 1):
                q[r, h, :, t - 1] = cell.initial[t]
    squared = (q - law) ** 2 - noise
    out = {}
    for target in TARGETS:
        regimens, h = _cells(target)
        value = float(np.nanmean(squared[regimens, h]))
        out[target] = float(np.sqrt(max(value, 0.0)))
    return out


def stack_weights(result: Any) -> dict[str, float]:
    """Per target, the mean network weight over its cells' nodes; NaN off a stacked fit."""
    stacks = result.repeats[0].joint.stacks
    out = {}
    for target in TARGETS:
        regimens, h = _cells(target)
        values = [
            weight
            for r in regimens
            for weight in stacks.get((list(REGIMENS)[r], HORIZONS[h]), _EMPTY).weights.values()
        ]
        out[target] = float(np.mean(values)) if values else float("nan")
    return out


@dataclass(frozen=True)
class _Empty:
    weights: Mapping[int, float]


_EMPTY = _Empty({})


def network_errors(frame: pd.DataFrame, cache: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """The heads' ``g_error`` and ``c_error`` of each network configuration the draw trained.

    As :func:`tests.studies.deep_ltmle_crossfit.nuisance_errors`: the treatment head against
    ``_g`` and the censoring head against ``1 - _c`` on every row that reaches its node.  A
    cache entry is matched to its configuration by its member count.
    """
    reached = ~np.isnan(frame[COLUMNS["treatment"]].to_numpy())
    n = len(frame)
    out: dict[str, dict[str, float]] = {}
    for fitted in cache.values():
        treatment = np.full((n, base.N_NODES), np.nan)
        censoring = np.full((n, base.N_NODES), np.nan)
        for _, test, _, predictions in fitted:
            treatment[test] = predictions.treatment
            censoring[test] = predictions.censoring
        members = 1 + len(getattr(fitted[0][2], "members_", ()))
        g = (treatment - frame[base.TRUE_G].to_numpy())[reached]
        c = (censoring - (1.0 - frame[base.RETENTION].to_numpy()))[reached]
        out["ensemble" if members > 1 else "canonical"] = {
            "g_error": float(np.sqrt(np.mean(g**2))),
            "c_error": float(np.sqrt(np.mean(c**2))),
        }
    return out


def law_reference(frame: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """S-c's ``law_q`` of a draw, from 1,000 simulated futures per row."""
    return base.law_q(frame, seed=seed)
