r"""Declared evidence for the opt-in improved Deep LTMLE joint fit (roadmap X94 part D, study S-d).

**Status: declared for its run** (plans ``rows/X94/sd-declaration.md``, 2026-12-04).  The
1,597-draw pilot sized :data:`DECLARED_REPLICATES` and selected :data:`SHIFT_GATED` and
:data:`X_GATED`; the run fits :data:`RUN_ARMS`.  Until the run registers, a stacked joint fit
reads ``experimental``.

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
JSn    reporting  JS with ``S`` on ``(W, L_{t-1}, L_t)``: a library that is not the law's own
                  Markov set
KS     gated      JS with the true treatment and retention probabilities declared: the
                  remainder is zero whatever the initial, so its SE calibration holds under
                  a known mechanism and JS - KS reads JS's remainder
XS1    control    JS with node ``t + 1``'s stacked initial read as node ``t``'s
XS2    control    JS with each node's weight forced to the candidate of larger held-out risk
XS3    control    JS with each weight chosen against the network's own one-step target
=====  =========  ==========================================================================

Every control is read against JS.  The X wrappers act on :mod:`cleverly.longitudinal.joint`'s
module attributes inside this harness, never in ``src/``.

**Per-draw nuisance readings.**  Each arm's row carries ``q_error``, the RMSE of the arm's own
stitched initial (``result.repeats[0].joint.stitched``) against ``law_q`` on the target's cells
(S-c's pooling), and ``q_n1`` to ``q_n5`` by node.  A stacked arm adds its network weight
(``weight``, and ``w_n<t>``) and the held-out risks of the network, the recursion and the stack
by node (``risk_network_n<t>``, ``risk_recursion_n<t>``, ``risk_stacked_n<t>``).  Network arms
carry the heads' ``g_error`` and ``c_error``; ``gcum_n<t>``, the probability-scale RMSE of the
cumulative treatment probability to node ``t``; and ``wratio_n<t>``, the RMSE of the relative
error of the cumulative inverse weight with censoring (:func:`network_errors`).  The remainder reading (``JS - KS``) and these columns tell a
learner miss from a construction defect, node by node.

**Limit.**  The declared ``S`` reads the law's own Markov set ``(W, L_t)``; JSn shows what a
library outside it does.  A user's library is the user's: the study measures the construction.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

import cleverly.longitudinal.joint as joint_module
from cleverly.longitudinal import LTMLE
from tests.parallel import STUDY_JOBS
from tests.studies import deep_ltmle_crossfit as base
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.fractional_glm import QuasiBinomialGLM

IMPLEMENTATION = "cleverly-deep-ltmle-stack"
SLUG = "deep-ltmle-stack"
SEED = 2026120297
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
        Arm("JSn", "reporting", "ensemble", "stack", "poly2prev", description="S on L_t-1 too"),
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
#: The property draws, from the 1,597-draw pilot's at-target sizing (plans
#: ``rows/X94/sd-declaration.md`` section 2): the twelve gated calibration rows pass with
#: probability 0.966 at SE ratio 1.
DECLARED_REPLICATES: int | None = 3_600
#: The paired-shift gates the pilot selected (``select_gates`` at power 0.99), in its signs.
SHIFT_GATED: dict[tuple[str, str], int] = {
    **{("XS1", target): 1 for target in TARGETS},
    ("XS2", "risk_always_t3"): 1,
    ("XS2", "risk_never_t3"): 1,
    ("XS2", "risk_never_t5"): 1,
    ("XS3", "risk_always_t3"): 1,
    ("XS3", "risk_never_t3"): -1,
    ("XS3", "ate_t3"): 1,
    ("XS3", "risk_always_t5"): 1,
    ("XS3", "risk_never_t5"): -1,
    ("XS3", "ate_t5"): 1,
}
#: The coverage-gated controls: XS1 on every target (pilot coverage 0.000 to 0.011).
X_GATED: frozenset[tuple[str, str]] = frozenset(("XS1", target) for target in TARGETS)
#: The arms of the declared run: every arm but J, whose canonical network S-c measured
#: (plan-d section 5: "J leaves the primary").
RUN_ARMS = tuple(label for label in ARMS if label != "J")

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
        "tests/studies/deep_ltmle_stack_properties.py",
        "tests/studies/deep_ltmle_stack_pilot.py",
        "tests/studies/deep_ltmle_crossfit.py",
        "tests/studies/deep_ltmle_crossfit_pilot.py",
        "tests/studies/canonical_ltmle.py",
        "tests/studies/canonical_ltmle_survival.py",
        "tests/studies/fractional_glm.py",
        "tests/studies/mtp_study_tools.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.deep_ltmle_stack",
    properties_module="tests.studies.deep_ltmle_stack_properties",
    property_cells={
        "interval_calibration": tuple(
            f"{target}__{kind}"
            for target in TARGETS
            for kind in (
                "stacked_initial",
                "stacked_declared",
                "network_initial",
                "recursion_only",
                "main_terms_library",
                "previous_node_library",
            )
        ),
        "standardized_bias": tuple(
            f"{target}__{kind}"
            for target in TARGETS
            for kind in ("stacked_initial", "stacked_declared")
        ),
    },
    # Reporting, declared before the run (plans rows/X94/sd-declaration.md section 4a): the
    # pilot predicts red JS rows with no defect (a conservative SE and a learner-remainder
    # bias), and a red row with no defect stays red under reporting with an owner row.
    publication_policy="reporting",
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


def node_previous_and_baseline(x: np.ndarray) -> np.ndarray:
    """:func:`node_and_baseline` plus the previous node's covariate ``L_{t-1}`` from node 2 on."""
    x = np.asarray(x)
    return x[:, [0, 1, 2, -2, -1]] if x.shape[1] > 4 else x[:, [0, 1, 2, -1]]


def stack_library(name: str) -> Any:
    """The recursion's learner: ``"poly2"``, the declared ``S``; ``"poly2prev"``, JSn's;
    ``"main"``, JSm's.

    ``poly2`` conditions on exactly the set ``law_q`` conditions on, the law's Markov set, so it
    can be near-exact; the row's limits say so, and JSn's library is not that set.

    ``poly2`` is a quasibinomial GLM on the degree-2 basis of :func:`node_and_baseline`.  The
    exploration screen (plans ``rows/X94/sd-screen.md``) found the same basis over the whole
    history overfits the late nodes.

    Every library's GLM opts into ``step_halving``: draw 73 of the pilot cycled without it
    (:mod:`tests.studies.fractional_glm`), and the flag changes only fits that would raise.
    """
    if name == "poly2":
        return make_pipeline(
            FunctionTransformer(node_and_baseline),
            PolynomialFeatures(2, include_bias=False),
            StandardScaler(),
            QuasiBinomialGLM(step_halving=True),
        )
    if name == "poly2prev":
        return make_pipeline(
            FunctionTransformer(node_previous_and_baseline),
            PolynomialFeatures(2, include_bias=False),
            StandardScaler(),
            QuasiBinomialGLM(step_halving=True),
        )
    if name == "main":
        return QuasiBinomialGLM(step_halving=True)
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
      own node-``t + 1`` initial in place of the stacked one, in the selection loop only; the
      stacked cell's ``regression_target`` keeps the stacked composition.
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
                calls = [0]

                def target(data: Any, carried: Any, time: int, cause: Any) -> Any:
                    # The first ``horizon`` calls are the selection loop (horizon .. 1); the
                    # ``regression_target`` loop after it keeps the stacked composition.
                    calls[0] += 1
                    if time < horizon and calls[0] <= horizon:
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


def initial_errors(result: Any, law: np.ndarray, noise: np.ndarray) -> dict[str, list[float]]:
    """Per target, the RMSE of the arm's stitched initial against ``law_q``: pooled over the
    target's cells (entry 0) and at each node ``1 .. 5`` (entries 1 to 5, NaN past the horizon).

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
        cells = squared[regimens, h]
        values = [_rmse(cells)]
        for t in range(base.N_NODES):
            values.append(_rmse(cells[..., t]) if t < HORIZONS[h] else float("nan"))
        out[target] = values
    return out


def _rmse(squared: np.ndarray) -> float:
    if not np.isfinite(squared).any():
        return float("nan")
    return float(np.sqrt(max(float(np.nanmean(squared)), 0.0)))


#: The stack record's per-node readings a row carries.
STACK_READINGS = ("weights", "network_risk", "recursion_risk", "stacked_risk")


def stack_readings(result: Any) -> dict[str, dict[str, list[float]]]:
    """Per target and reading of :data:`STACK_READINGS`, the mean over the target's regimens,
    pooled over nodes (entry 0) and at each node ``1 .. 5``; all NaN off a stacked fit."""
    stacks = result.repeats[0].joint.stacks
    out: dict[str, dict[str, list[float]]] = {}
    for target in TARGETS:
        regimens, h = _cells(target)
        keys = [(list(REGIMENS)[r], HORIZONS[h]) for r in regimens]
        records = [stacks[key] for key in keys if key in stacks]
        out[target] = {}
        for name in STACK_READINGS:
            by_node = [
                [float(getattr(record, name).get(t, np.nan)) for record in records]
                for t in range(1, base.N_NODES + 1)
            ]
            pooled = [value for values in by_node for value in values]
            out[target][name] = [_mean(pooled)] + [_mean(values) for values in by_node]
    return out


def _mean(values: list[float]) -> float:
    finite = [value for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def network_errors(frame: pd.DataFrame, cache: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The heads' errors of each network configuration the draw trained.

    As :func:`tests.studies.deep_ltmle_crossfit.nuisance_errors`: ``g_error``, the treatment head
    against ``_g``, and ``c_error``, the censoring head against ``1 - _c``, on every row that
    reaches its node; ``g_cumulative``, by node, the RMSE of the cumulative product
    :math:`\\hat g_{1:t}` of the observed arms' probabilities against the law's, on the
    probability scale, on the rows that reach node ``t``; and ``weight_ratio``, by node, the RMSE
    of :math:`g_{1:t} c_{1:t} / (\\hat g_{1:t} \\hat c_{1:t}) - 1`, the relative error of the
    cumulative inverse weight with the censoring factor, which is the factor the remainder
    carries.  A cache entry is matched to its configuration by its member count.
    """
    reached = ~np.isnan(frame[COLUMNS["treatment"]].to_numpy())
    arms = frame[COLUMNS["treatment"]].to_numpy()
    truth = frame[base.TRUE_G].to_numpy()
    true_cum = np.cumprod(np.where(reached, np.where(arms == 1, truth, 1.0 - truth), 1.0), axis=1)
    retention = frame[base.RETENTION].to_numpy()
    true_weight = true_cum * np.cumprod(np.where(reached, retention, 1.0), axis=1)
    n = len(frame)
    out: dict[str, dict[str, Any]] = {}
    for fitted in cache.values():
        treatment = np.full((n, base.N_NODES), np.nan)
        censoring = np.full((n, base.N_NODES), np.nan)
        for _, test, _, predictions in fitted:
            treatment[test] = predictions.treatment
            censoring[test] = predictions.censoring
        members = 1 + len(getattr(fitted[0][2], "members_", ()))
        g = (treatment - truth)[reached]
        c = (censoring - (1.0 - frame[base.RETENTION].to_numpy()))[reached]
        fitted_arm = np.where(reached, np.where(arms == 1, treatment, 1.0 - treatment), 1.0)
        fitted_cum = np.cumprod(fitted_arm, axis=1)
        gap = fitted_cum - true_cum
        fitted_weight = fitted_cum * np.cumprod(np.where(reached, 1.0 - censoring, 1.0), axis=1)
        ratio = true_weight / fitted_weight - 1.0
        out["ensemble" if members > 1 else "canonical"] = {
            "g_error": float(np.sqrt(np.mean(g**2))),
            "c_error": float(np.sqrt(np.mean(c**2))),
            "g_cumulative": [
                float(np.sqrt(np.mean(gap[reached[:, t], t] ** 2))) for t in range(base.N_NODES)
            ],
            "weight_ratio": [
                float(np.sqrt(np.mean(ratio[reached[:, t], t] ** 2))) for t in range(base.N_NODES)
            ],
        }
    return out


def law_reference(frame: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """S-c's ``law_q`` of a draw, from 1,000 simulated futures per row."""
    return base.law_q(frame, seed=seed)


# ---------------------------------------------------------------------------- the table phase


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    if scenario != SCENARIO:
        raise KeyError(scenario)
    return base.sample(n, seed), dict(TRUTH)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def fit_seed(replicate: int) -> int:
    """The outer folds and network seed of table replicate ``replicate``."""
    return int(np.random.SeedSequence((SEED, 1, replicate)).generate_state(1)[0] % (2**31 - 1))


def primary_rows(
    result: Any, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """JS's rows, one per estimand, on the identity scale."""
    from tests.studies.canonical_ltmle import regimen_rows
    from tests.studies.canonical_ltmle_survival import horizon_initials

    means = tuple(name for name in ESTIMANDS if name.startswith("risk_regimen"))
    contrasts = tuple(name for name in ESTIMANDS if name.startswith("ate_regimen"))
    initials = horizon_initials(result, means, contrasts)
    return regimen_rows(STUDY, result, truth, initials, ESTIMANDS, scenario, replicate, n=result.n)


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    result = fit_arm("JS", frame, fit_seed(replicate))
    sample_frame = frame.drop(columns=[*base.TRUE_G, *base.WRONG_G, *base.RETENTION])
    sample_frame.insert(0, "fold", result.folds.assignment)
    sample_frame.insert(0, "replicate", replicate)
    sample_frame.insert(0, "scenario", scenario)
    truth_rows = [
        {"scenario": scenario, "replicate": replicate, "estimand": name, "truth": value}
        for name, value in truth.items()
    ]
    return sample_frame, truth_rows, primary_rows(result, truth, scenario, replicate)


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, block: Sequence[int] | None = None
) -> replication.PhaseResult:
    """The table phase: JS at every replicate of the scenario, or at ``block``'s replicates only
    (one shard of a split run)."""
    chosen = range(replicates) if block is None else block
    outcomes = replication.fit_primary(
        [(SCENARIO, replicate, n) for replicate in chosen],
        _replicate,
        draw=_draw,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    samples = pd.concat([sample for sample, _, _ in outcomes.kept], ignore_index=True)
    truth_frame = pd.DataFrame([row for _, rows, _ in outcomes.kept for row in rows])
    estimates = pd.DataFrame([row for _, _, rows in outcomes.kept for row in rows])
    return replication.result(
        outcomes, estimates.loc[:, list(REPLICATE_COLUMNS)], samples=samples, truths=truth_frame
    )
