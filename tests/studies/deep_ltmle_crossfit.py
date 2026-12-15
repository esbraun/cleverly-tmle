r"""Declared evidence for the Deep LTMLE joint learner (roadmap X94 part (c), study S-c).

**Status: piloted, declared run not made.**  The pilot
(:mod:`tests.studies.deep_ltmle_crossfit_pilot`) ran and extended to 1,600 draws.  J's SE ratio
is 1.08 to 1.16 on every target, beyond the study guide's conservative reading, so no outcome of
the declared run could give the joint fit a row, and the owner chose not to make it (2026-12-02).
:data:`DECLARED_REPLICATES` stays ``None``, so the property phase refuses the declared run, and a
joint fit reads ``experimental``.  The pilot's reading is ``tests/diagnostics/x94_sc/``.

**What it validates.**  The joint path as estimator code: that the network's stitched initials,
its regression targets, the fold constants and the regimen pass meet the shipped pooled
targeting so that the interval is calibrated.  It does not validate the transformer as a
learner (X94 plan, section 0).

**Law** (X94 plan 5.1, :func:`sample`).  :math:`W \in \mathbb{R}^3` uniform on
:math:`[-1, 1]`, :math:`f(W) = W_1^2 - 1/3`, :math:`L_0 = A_0 = 0`, and at each node
:math:`t = 1, \dots, 5`:

* :math:`L_t = 0.5 L_{t-1} - 0.3 A_{t-1} + 0.3 W_2 + N(0, 1)`;
* :math:`\operatorname{logit} P(A_1 = 1) = 0.5 \tanh L_1 + 2.5 f(W)`, and for :math:`t \ge 2`
  :math:`\operatorname{logit} P(A_t = 1) = -2 + 4 A_{t-1} + 0.5 \tanh L_t + 0.5 f(W)`;
* :math:`\operatorname{logit} P(\text{censored at } t) = -4 + 0.4 W_3^2`;
* among the observed, :math:`\operatorname{logit} P(Y_t = 1) = -3.4 + 0.4 L_t + 0.3 L_t^2 +
  1.5 f(W) + A_t(-0.5 + 2 f(W)) + 0.2 t / T`.

Regimens always treat and never treat; the reported parameters are each regimen's risk and their
difference at the interior horizon :math:`k = 3` and at the end of follow-up :math:`k = 5`, six
per arm, from one fit.

**Arms on each draw** (:data:`ARMS`, :func:`fit_arm`).  Every arm fits the same draw with the
same outer folds.  J, K, M and the X controls share J's fold networks: :func:`shared_networks`
memoizes :func:`cleverly.longitudinal.joint.fit_networks` within one replicate, keyed by a hash of
the network inputs and the learner's parameters, so no cache outlives the replicate.  Each arm
counts the warnings its fit raises (:data:`WARNING_COLUMNS`), so a red-cell diagnosis can read
the bound and positivity warnings.

=====  =========  ==========================================================================
arm    role       fit
=====  =========  ==========================================================================
J      gated      ``LTMLE(n_folds=5, joint_learner=TDTransformer())`` at the defaults
K      gated      J's fit with the true treatment and retention probabilities declared: the
                  heads are trained and not read, and the remainder is zero
K0     reporting  shipped ``LTMLE(n_folds=5)`` with K's declarations and a main-terms
                  quasibinomial outcome learner, no network: the first comparison of the
                  red-cell diagnosis
M      reporting  K with the treatment factor declared from the true ``g`` with its ``f(W)``
                  terms removed, so the estimate leans on the network's ``Q``
X1     control    M with the regimen-pass sequential mean replaced by the observed pass's
                  (:func:`observed_pass`)
X2     control    M with node ``t + 1``'s regimen-pass head read as node ``t``'s at nodes
                  ``1 .. k - 1`` (:func:`shifted_read`)
XK1    control    X1's mutation on K, whose remainder is zero, so K's own band witnesses it
XK2    control    X2's mutation on K
=====  =========  ==========================================================================

Each control is read against its host (:attr:`Arm.base`): X1 and X2 against M, XK1 and XK2
against K.

The X wrappers act on what :func:`~cleverly.longitudinal.joint.fit_networks` returns, in this
harness, never in ``src/``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

import cleverly.longitudinal.joint as joint_module
from cleverly.longitudinal import LTMLE
from tests.parallel import STUDY_JOBS
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.fractional_glm import QuasiBinomialGLM

IMPLEMENTATION = "cleverly-deep-ltmle-crossfit"
SLUG = "deep-ltmle-crossfit"
SEED = 2026113094
FAILURE_BOUND = 0.01

#: The law's size and the fit's split.
N_NODES = 5
PRIMARY_N = 2_000
N_FOLDS = 5
HORIZONS = (3, 5)
REGIMENS: dict[str, int] = {"always": 1, "never": 0}
REFERENCE = "never"
SCENARIO = "deep_ltmle_survival"

#: The parameters each arm reports.
TARGETS: dict[str, str] = {
    f"{name}_t{horizon}": estimand
    for horizon in HORIZONS
    for name, estimand in (
        ("risk_always", f"risk_regimen[always @ t={horizon}]"),
        ("risk_never", f"risk_regimen[never @ t={horizon}]"),
        ("ate", f"ate_regimen[always vs never @ t={horizon}]"),
    )
}
ESTIMANDS = tuple(TARGETS.values())


@dataclass(frozen=True)
class Arm:
    """One arm: its declared mechanisms, whether it reads the network, and its role."""

    label: str
    role: str
    network: bool
    treatment: str | None
    censoring: bool
    mutation: str | None = None
    description: str = ""
    #: A control's host: the arm it mutates, which its paired shift is read against.
    base: str | None = None


#: The arms, in the order a replicate fits them.  ``treatment`` names the declared treatment
#: factor (``"true"`` or ``"wrong"``) or ``None`` for the head.
ARMS: dict[str, Arm] = {
    arm.label: arm
    for arm in (
        Arm("J", "gated", True, None, False, description="default joint fit"),
        Arm("K", "gated", True, "true", True, description="true mechanism declared"),
        Arm("K0", "reporting", False, "true", True, description="shipped LTMLE, main terms"),
        Arm("M", "reporting", True, "wrong", True, description="wrong treatment factor"),
        Arm("X1", "control", True, "wrong", True, "observed_pass", "observed pass on M", "M"),
        Arm("X2", "control", True, "wrong", True, "shifted_read", "t + 1 read as t on M", "M"),
        Arm("XK1", "control", True, "true", True, "observed_pass", "observed pass on K", "K"),
        Arm("XK2", "control", True, "true", True, "shifted_read", "t + 1 read as t on K", "K"),
    )
}
GATED_ARMS = tuple(label for label, arm in ARMS.items() if arm.role == "gated")
CONTROL_ARMS = tuple(label for label, arm in ARMS.items() if arm.role == "control")
#: Each control's host.
CONTROL_BASE: dict[str, str] = {label: str(ARMS[label].base) for label in CONTROL_ARMS}

#: The pilot's draws (X94 plan 5.1, "Size"), and the draws its declared extension reaches when
#: a J or K row fails the plug-in screen (guide/studies.md "Sizing"; one network serves every
#: arm, so the extension fits them all).
PILOT_DRAWS = 400
EXTENSION_DRAWS = 1_600
#: The at-target count of the twelve gated calibration rows: the smallest multiple of 400 at
#: which a calibrated row passes with probability at least 0.90 and the twelve together with
#: at least 0.95 (:func:`tests.studies.deep_ltmle_crossfit_pilot.at_target_replicates`).  The
#: gated X coverage controls can raise it; the pilot declares the count.
AT_TARGET_REPLICATES = 3_600
#: The primary's replicates: the guide's minimum.
PRIMARY_REPLICATES = 1_000
#: Set by the pilot (:func:`tests.studies.deep_ltmle_crossfit_pilot.declare`).  ``None`` until
#: then, and the property phase refuses the declared run while it is.
DECLARED_REPLICATES: int | None = None
#: ``(control arm, target)`` pairs whose paired shift against the host is powered in the pilot,
#: each with the sign of the pilot's shift.  The design test requires the run's shift
#: ``|mean(X - host)| > 2.576 * sd / sqrt(R)`` in that sign at every pair.  Empty until the
#: pilot selects them.
SHIFT_GATED: dict[tuple[str, str], int] = {}
#: ``(control arm, target)`` pairs whose coverage the pilot gates (shift-powered and the pilot's
#: upper 99% coverage bound below 0.75); empty until the pilot selects them.  Every other control
#: cell publishes as a diagnostic row.
X_GATED: frozenset[tuple[str, str]] = frozenset()

#: Truths at the end of follow-up from X94 plan 5.1 (10^6 intervened units).  The declaration
#: commits every truth from one 10^7-unit hazard-product run (:func:`truths`, :data:`TRUTH`).
PLAN_TRUTHS = {
    "risk_regimen[always @ t=5]": 0.226,
    "risk_regimen[never @ t=5]": 0.300,
    "ate_regimen[always vs never @ t=5]": -0.074,
}
#: The units and seed of the committed truths.
TRUTH_UNITS = 10_000_000
TRUTH_SEED = 2026113095

STUDY = StudyRecord(
    name="cross-fitted Deep LTMLE joint learner",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "deep_ltmle_crossfit",
    document="docs/technical-reference/method-evidence/deep-ltmle-crossfit.md",
    anchor="cross-fitted-deep-ltmle-joint-learner",
    scenarios={SCENARIO: ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/deep_ltmle_crossfit.py",
        "tests/studies/deep_ltmle_crossfit_properties.py",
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
    runner_module="tests.studies.deep_ltmle_crossfit",
    properties_module="tests.studies.deep_ltmle_crossfit_properties",
    property_cells={
        "interval_calibration": tuple(
            f"{target}__{kind}"
            for target in TARGETS
            for kind in ("joint_default", "joint_declared", "shipped_declared", "wrong_treatment")
        ),
    },
    publication_policy="gated",
)

CONFIGURATION = {
    "construction": "deep_ltmle_joint_learner",
    "outcome_kind": "absorbing_event",
    "cross_fit": True,
    "outer_folds": N_FOLDS,
    "horizons": list(HORIZONS),
    "regimens": list(REGIMENS),
    "arms": {label: arm.description for label, arm in ARMS.items()},
    "network": "TDTransformer() at its defaults",
    "variance_method": "ic",
}

#: The frame's role keywords.
COLUMNS: dict[str, Any] = {
    "outcome": [f"Y{t}" for t in range(1, N_NODES + 1)],
    "treatment": [f"A{t}" for t in range(1, N_NODES + 1)],
    "baseline": ["W1", "W2", "W3"],
    "time_varying": [[f"L{t}"] for t in range(1, N_NODES + 1)],
    "censoring": [f"C{t}" for t in range(1, N_NODES + 1)],
}
#: The law's own mechanism, carried beside each draw: ``P(A_t = 1 | past)`` under the true and
#: the wrong treatment factor, and the retention ``P(C_t = 1 | past)``.
TRUE_G = [f"_g{t}" for t in range(1, N_NODES + 1)]
WRONG_G = [f"_gw{t}" for t in range(1, N_NODES + 1)]
RETENTION = [f"_c{t}" for t in range(1, N_NODES + 1)]
#: The warnings an arm's fit raised, by kind (:func:`warning_counts`).
WARNING_COLUMNS = ("bound_warnings", "positivity_warnings", "other_warnings")


# ------------------------------------------------------------------------------------ the law


def f_of(w: np.ndarray) -> np.ndarray:
    """:math:`f(W) = W_1^2 - 1/3`, mean zero under the uniform law."""
    return w[:, 0] ** 2 - 1.0 / 3.0


def treatment_logit(t: int, covariate: np.ndarray, previous: np.ndarray, f: np.ndarray) -> Any:
    """The true treatment log-odds at node ``t``."""
    if t == 1:
        return 0.5 * np.tanh(covariate) + 2.5 * f
    return -2.0 + 4.0 * previous + 0.5 * np.tanh(covariate) + 0.5 * f


def wrong_treatment_logit(t: int, covariate: np.ndarray, previous: np.ndarray) -> Any:
    """Arm M's declared treatment log-odds: the true one with its ``f(W)`` terms removed."""
    if t == 1:
        return 0.5 * np.tanh(covariate)
    return -2.0 + 4.0 * previous + 0.5 * np.tanh(covariate)


def censoring_logit(w: np.ndarray) -> np.ndarray:
    """The log-odds of censoring at any node."""
    return -4.0 + 0.4 * w[:, 2] ** 2


def outcome_logit(t: int, covariate: np.ndarray, treated: Any, f: np.ndarray) -> Any:
    """The log-odds of the event at node ``t`` among the observed."""
    return (
        -3.4
        + 0.4 * covariate
        + 0.3 * covariate**2
        + 1.5 * f
        + treated * (-0.5 + 2.0 * f)
        + 0.2 * t / N_NODES
    )


def sample(n: int, seed: int) -> pd.DataFrame:
    """One draw of the law, with the law's mechanism in the underscored columns.

    A unit censored at ``t`` keeps ``L_t``, ``A_t`` and ``C_t = 0`` and loses everything after;
    a unit with an event at ``t`` has ``Y = 1`` from ``t`` on and no later node.  The mechanism
    columns are finite on every row, so the declared arrays need no fill.
    """
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1.0, 1.0, (n, 3))
    f = f_of(w)
    cols: dict[str, Any] = {"W1": w[:, 0], "W2": w[:, 1], "W3": w[:, 2]}
    covariate = np.zeros(n)
    previous = np.zeros(n)
    alive = np.ones(n, dtype=bool)
    observed = np.ones(n, dtype=bool)
    mechanism: dict[str, np.ndarray] = {}
    for t in range(1, N_NODES + 1):
        cov = 0.5 * covariate - 0.3 * previous + 0.3 * w[:, 1] + rng.normal(size=n)
        g = expit(treatment_logit(t, cov, previous, f))
        treated = (rng.uniform(size=n) < g).astype(float)
        retention = 1.0 - expit(censoring_logit(w))
        censored = rng.uniform(size=n) >= retention
        event = (rng.uniform(size=n) < expit(outcome_logit(t, cov, treated, f))).astype(float)
        live = alive & observed
        cols[f"L{t}"] = np.where(live, cov, np.nan)
        cols[f"A{t}"] = np.where(live, treated, np.nan)
        stay = live & ~censored
        cols[f"C{t}"] = np.where(live, stay.astype(float), np.nan)
        cols[f"Y{t}"] = np.where(~alive & observed, 1.0, np.where(stay, event, np.nan))
        mechanism[f"_g{t}"] = g
        mechanism[f"_gw{t}"] = expit(wrong_treatment_logit(t, cov, previous))
        mechanism[f"_c{t}"] = retention
        observed = observed & ~(live & censored)
        alive = alive & ~(stay & (event == 1))
        covariate, previous = cov, treated
    return pd.DataFrame({**cols, **mechanism})


def truths(n: int = TRUTH_UNITS, seed: int = TRUTH_SEED) -> dict[str, tuple[float, float]]:
    """Each estimand's truth and Monte Carlo SE, from ``n`` intervened units.

    Each unit carries both regimens on one draw of ``W`` and of the covariate noise, and
    contributes its intervened risk by the hazard product ``1 - prod_t (1 - h_t)`` instead of a
    drawn event, so the SE is the SD of the per-unit risk (or of the per-unit difference) over
    ``sqrt(n)``.
    """
    rng = np.random.default_rng(seed)
    chunk = 1_000_000
    names = [*REGIMENS, "ate"]
    sums = {name: np.zeros(N_NODES) for name in names}
    squares = {name: np.zeros(N_NODES) for name in names}
    done = 0
    while done < n:
        size = min(chunk, n - done)
        w = rng.uniform(-1.0, 1.0, (size, 3))
        noise = rng.normal(size=(size, N_NODES))
        f = f_of(w)
        risks: dict[str, np.ndarray] = {}
        for label, arm in REGIMENS.items():
            covariate = np.zeros(size)
            previous = np.zeros(size)
            survival = np.ones(size)
            risk = np.empty((size, N_NODES))
            for t in range(1, N_NODES + 1):
                covariate = 0.5 * covariate - 0.3 * previous + 0.3 * w[:, 1] + noise[:, t - 1]
                survival = survival * (1.0 - expit(outcome_logit(t, covariate, float(arm), f)))
                risk[:, t - 1] = 1.0 - survival
                previous = np.full(size, float(arm))
            risks[label] = risk
        risks["ate"] = risks["always"] - risks["never"]
        for name in names:
            sums[name] += risks[name].sum(axis=0)
            squares[name] += (risks[name] ** 2).sum(axis=0)
        done += size
    values: dict[str, tuple[float, float]] = {}
    for horizon in HORIZONS:
        for name in names:
            mean = sums[name][horizon - 1] / n
            variance = squares[name][horizon - 1] / n - mean**2
            estimand = (
                f"ate_regimen[always vs never @ t={horizon}]"
                if name == "ate"
                else f"risk_regimen[{name} @ t={horizon}]"
            )
            values[estimand] = (float(mean), float(np.sqrt(max(variance, 0.0) / n)))
    return values


#: The committed truths, from :func:`truths` at :data:`TRUTH_UNITS` and :data:`TRUTH_SEED`,
#: each with its Monte Carlo SE.  The design test recomputes them at 10^6 units.
TRUTH_WITH_SE: dict[str, tuple[float, float]] = {
    "risk_regimen[always @ t=3]": (0.1463584, 0.0000519),
    "risk_regimen[never @ t=3]": (0.1850878, 0.0000458),
    "ate_regimen[always vs never @ t=3]": (-0.0387294, 0.0000296),
    "risk_regimen[always @ t=5]": (0.2258472, 0.0000687),
    "risk_regimen[never @ t=5]": (0.2997623, 0.0000579),
    "ate_regimen[always vs never @ t=5]": (-0.0739151, 0.0000413),
}
TRUTH: dict[str, float] = {name: value for name, (value, _) in TRUTH_WITH_SE.items()}


def positivity_budget(n: int, seed: int, treatment: str = "true") -> dict[str, dict[str, float]]:
    """Per regimen: the share of follower weight mass below the default cumulative bound 0.01,
    the share of units that follow it to the end, the largest weight and the effective sample
    size per unit, under the true retention and ``treatment``'s factor."""
    frame = sample(n, seed)
    columns = TRUE_G if treatment == "true" else WRONG_G
    out: dict[str, dict[str, float]] = {}
    for label, arm in REGIMENS.items():
        cumulative = np.ones(n)
        following = np.ones(n, dtype=bool)
        for t in range(1, N_NODES + 1):
            treated = frame[f"A{t}"].to_numpy()
            reached = ~np.isnan(treated)
            g = frame[columns[t - 1]].to_numpy()
            factor = (g if arm == 1 else 1.0 - g) * frame[RETENTION[t - 1]].to_numpy()
            cumulative = np.where(reached, cumulative * factor, cumulative)
            following &= ~reached | (treated == arm)
            following &= ~reached | (frame[f"C{t}"].to_numpy() == 1.0)
        weights = np.where(following, 1.0 / cumulative, 0.0)
        mass = weights.sum()
        out[label] = {
            "below_bound_mass": float(weights[cumulative < 0.01].sum() / mass),
            "followers": float(following.mean()),
            "max_weight": float(weights.max()),
            "ess_per_unit": float(mass**2 / np.sum(weights**2) / n),
        }
    return out


# ---------------------------------------------------------------------------- shared networks


def _digest(*parts: Any) -> str:
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            digest.update(str((part.dtype, part.shape)).encode())
            digest.update(np.ascontiguousarray(part).tobytes())
        else:
            digest.update(json.dumps(part, sort_keys=True, default=repr).encode())
    return digest.hexdigest()


def network_key(
    data: Any,
    plans: Sequence[Any],
    horizons: Sequence[int],
    *,
    folds: Any,
    learner: Any,
    scaler: Any,
    seed: Any,
) -> str:
    """What every ``fit_panel`` of one ``fit_networks`` call reads: the tokens, the followers,
    the arms, the horizons, the weights, the split and the learner's parameters."""
    tokens = joint_module.panel_tokens(data, scaler=scaler)
    arms, followers = joint_module._plan_inputs(data, plans)
    return _digest(
        tokens.padded(),
        tokens.visible,
        followers,
        arms,
        list(horizons),
        np.asarray(data.weights, dtype=float),
        np.asarray(folds.assignment),
        learner.get_params(deep=False),
        seed,
    )


@contextlib.contextmanager
def shared_networks() -> Iterator[dict[str, Any]]:
    """Memoize :func:`~cleverly.longitudinal.joint.fit_networks` for one replicate.

    The first arm that fits a network trains it; every later arm with the same inputs re-targets
    the same fold networks.  The cache lives for the ``with`` block only.
    """
    cache: dict[str, Any] = {}
    original = joint_module.fit_networks

    def memoized(data: Any, plans: Any, horizons: Any, **kwargs: Any) -> Any:
        key = network_key(
            data,
            plans,
            horizons,
            folds=kwargs["folds"],
            learner=kwargs["learner"],
            scaler=kwargs["scaler"],
            seed=kwargs.get("learner_seed"),
        )
        if key not in cache:
            cache[key] = original(data, plans, horizons, **kwargs)
        return cache[key]

    joint_module.fit_networks = memoized
    try:
        yield cache
    finally:
        joint_module.fit_networks = original


def observed_pass(fits: list[tuple[Any, ...]], horizons: Sequence[int]) -> list[tuple[Any, ...]]:
    """X1: each fold's regimen-pass sequential mean replaced by the observed pass's."""
    return [
        (train, test, network, replace(predictions, q_regimen=predictions.q_observed))
        for train, test, network, predictions in fits
    ]


def shifted_read(fits: list[tuple[Any, ...]], horizons: Sequence[int]) -> list[tuple[Any, ...]]:
    """X2: node ``t + 1``'s regimen-pass head read as node ``t``'s, at nodes ``1 .. k - 1``.

    The horizon node ``k`` has no node-``k + 1`` head and stays as fitted.
    """
    out = []
    for train, test, network, predictions in fits:
        q = np.array(predictions.q_regimen, copy=True)
        for h, horizon in enumerate(horizons):
            for t in range(1, horizon):
                q[:, h, :, t - 1] = predictions.q_regimen[:, h, :, t]
        out.append((train, test, network, replace(predictions, q_regimen=q)))
    return out


MUTATIONS: dict[str, Callable[[list[tuple[Any, ...]], Sequence[int]], list[tuple[Any, ...]]]] = {
    "observed_pass": observed_pass,
    "shifted_read": shifted_read,
}


@contextlib.contextmanager
def mutated(name: str | None) -> Iterator[None]:
    """Apply one X mutation to what ``fit_networks`` returns, inside the harness only."""
    if name is None:
        yield
        return
    inner = joint_module.fit_networks
    mutation = MUTATIONS[name]

    def broken(data: Any, plans: Any, horizons: Any, **kwargs: Any) -> Any:
        return mutation(inner(data, plans, horizons, **kwargs), tuple(horizons))

    joint_module.fit_networks = broken
    try:
        yield
    finally:
        joint_module.fit_networks = inner


# ----------------------------------------------------------------------------------- the fits


def _declared(frame: pd.DataFrame, arm: Arm) -> dict[str, Any]:
    declared: dict[str, Any] = {}
    if arm.treatment is not None:
        columns = TRUE_G if arm.treatment == "true" else WRONG_G
        declared["treatment_probabilities"] = frame[columns].to_numpy()
    if arm.censoring:
        declared["censoring_probabilities"] = frame[RETENTION].to_numpy()
    return declared


def warning_counts(caught: Sequence[warnings.WarningMessage]) -> dict[str, int]:
    """The caught warnings by kind: the cumulative-bound truncation warning, any other
    positivity warning, and every other warning."""
    from cleverly.exceptions import PositivityWarning

    counts = dict.fromkeys(WARNING_COLUMNS, 0)
    for record in caught:
        if issubclass(record.category, PositivityWarning):
            kind = "bound" if "truncation" in str(record.message) else "positivity"
        else:
            kind = "other"
        counts[f"{kind}_warnings"] += 1
    return counts


def fit_arm(
    label: str,
    frame: pd.DataFrame,
    seed: int,
    *,
    network: Any = None,
    counts: dict[str, int] | None = None,
) -> Any:
    """One arm's fit of ``frame`` with outer folds and network seed from ``seed``.

    ``network`` is the ``TDTransformer`` template; ``None`` is the default one.  An arm that
    reads the network inside :func:`shared_networks` reuses an earlier arm's fold networks.
    The fit's warnings are recorded and not shown; ``counts``, when given, receives them by
    kind (:func:`warning_counts`).
    """
    from cleverly.learners.torch import TDTransformer

    arm = ARMS[label]
    data = frame.drop(columns=[*TRUE_G, *WRONG_G, *RETENTION])
    if arm.network:
        estimator = LTMLE(
            REGIMENS,
            reference=REFERENCE,
            horizons=HORIZONS,
            n_folds=N_FOLDS,
            joint_learner=TDTransformer() if network is None else network,
            random_state=seed,
        )
    else:
        estimator = LTMLE(
            REGIMENS,
            reference=REFERENCE,
            horizons=HORIZONS,
            n_folds=N_FOLDS,
            outcome_learner=QuasiBinomialGLM(),
            pseudo_learner=QuasiBinomialGLM(),
            random_state=seed,
        )
    with warnings.catch_warnings(record=True) as caught, mutated(arm.mutation):
        warnings.simplefilter("always")
        result = estimator.fit(data, **COLUMNS, **_declared(frame, arm))
    if counts is not None:
        counts.update(warning_counts(caught))
    return result


def fit_all(
    frame: pd.DataFrame,
    seed: int,
    *,
    arms: Sequence[str] = tuple(ARMS),
    network: Any = None,
    counts: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Every arm of one draw, sharing J's fold networks; ``counts`` receives each arm's
    warnings."""
    fits: dict[str, Any] = {}
    with shared_networks():
        for label in arms:
            held: dict[str, int] = {}
            fits[label] = fit_arm(label, frame, seed, network=network, counts=held)
            if counts is not None:
                counts[label] = held
    return fits


# ---------------------------------------------------------------------- the nuisance error


def law_q(
    frame: pd.DataFrame, *, paths: int = 1_000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    r"""The law's regimen-pass sequential means and their Monte Carlo variance.

    ``(R, K, n, T)`` arrays laid out as ``JointPredictions.q_regimen``: at node ``t`` of
    regimen ``r`` and horizon ``k >= t``, on every row at risk at ``t`` under ``r`` (it reached
    ``t`` and followed ``r`` before), :math:`Q^{r,k}_t = 1 - E[\prod_{s=t}^{k} (1 - h_s) \mid
    W, L_t]` with ``A_s = d`` from ``t`` on, as a mean over ``paths`` simulated futures of the
    covariate; ``nan`` elsewhere.  The second array is each value's Monte Carlo variance.
    """
    n = len(frame)
    shape = (len(REGIMENS), len(HORIZONS), n, N_NODES)
    law = np.full(shape, np.nan)
    noise = np.full(shape, np.nan)
    arms = frame[COLUMNS["treatment"]].to_numpy()
    reached = ~np.isnan(arms)
    w = frame[COLUMNS["baseline"]].to_numpy()
    f = f_of(w)
    covariates = frame[[name for [name] in COLUMNS["time_varying"]]].to_numpy()
    rng = np.random.default_rng(seed)
    last = max(HORIZONS)
    for r, arm in enumerate(REGIMENS.values()):
        followed = np.ones(n, dtype=bool)
        for t in range(1, last + 1):
            rows = np.flatnonzero(reached[:, t - 1] & followed)
            followed &= ~reached[:, t - 1] | (arms[:, t - 1] == arm)
            if rows.size == 0:
                continue
            state = np.repeat(covariates[rows, t - 1][:, None], paths, axis=1)
            survival = np.ones((rows.size, paths))
            for node in range(t, last + 1):
                if node > t:
                    state = (
                        0.5 * state
                        - 0.3 * arm
                        + 0.3 * w[rows, 1][:, None]
                        + rng.normal(size=state.shape)
                    )
                survival *= 1.0 - expit(outcome_logit(node, state, float(arm), f[rows][:, None]))
                if node in HORIZONS:
                    risk = 1.0 - survival
                    h = HORIZONS.index(node)
                    law[r, h, rows, t - 1] = risk.mean(axis=1)
                    noise[r, h, rows, t - 1] = risk.var(axis=1, ddof=1) / paths
    return law, noise


def nuisance_errors(
    frame: pd.DataFrame, fitted: Sequence[tuple[Any, ...]], *, paths: int = 1_000, seed: int = 0
) -> dict[str, Any]:
    r"""The root mean squared error of the fold networks' held-out heads against the law.

    ``fitted`` is what :func:`~cleverly.longitudinal.joint.fit_networks` returned for ``frame``
    (the cache of :func:`shared_networks`).

    * ``g_error``: the treatment head against ``_g`` on every row that reaches its node.
    * ``c_error``: the censoring head, :math:`P(C_t = 0)`, against ``1 - _c`` on the same rows.
    * ``q_error``, per target: the regimen-pass head :math:`\hat Q^{r,k}_t` against
      :func:`law_q` on every row at risk, pooled over the nodes ``t <= k`` and, for a
      difference, over both regimens.  Each row's Monte Carlo variance is subtracted from its
      squared error, so the reading is unbiased for the mean squared error.
    """
    n = len(frame)
    treatment = np.full((n, N_NODES), np.nan)
    censoring = np.full((n, N_NODES), np.nan)
    q = np.full((len(REGIMENS), len(HORIZONS), n, N_NODES), np.nan)
    for _, test, _, predictions in fitted:
        treatment[test] = predictions.treatment
        censoring[test] = predictions.censoring
        q[:, :, test] = predictions.q_regimen
    reached = ~np.isnan(frame[COLUMNS["treatment"]].to_numpy())
    law, noise = law_q(frame, paths=paths, seed=seed)
    squared = (q - law) ** 2 - noise
    q_error: dict[str, float] = {}
    for target, estimand in TARGETS.items():
        h = HORIZONS.index(int(target.rsplit("_t", 1)[1]))
        labels = list(REGIMENS) if estimand.startswith("ate") else [target.split("_")[1]]
        cells = squared[[list(REGIMENS).index(label) for label in labels], h]
        q_error[target] = float(np.sqrt(max(float(np.nanmean(cells)), 0.0)))
    return {
        "g_error": float(np.sqrt(np.mean((treatment - frame[TRUE_G].to_numpy())[reached] ** 2))),
        "c_error": float(
            np.sqrt(np.mean((censoring - (1.0 - frame[RETENTION].to_numpy()))[reached] ** 2))
        ),
        "q_error": q_error,
    }


# ---------------------------------------------------------------------------- primary rows


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    if scenario != SCENARIO:
        raise KeyError(scenario)
    return sample(n, seed), dict(TRUTH)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def fit_seed(replicate: int) -> int:
    """The outer folds and network seed of primary replicate ``replicate``."""
    return int(np.random.SeedSequence((SEED, 1, replicate)).generate_state(1)[0] % (2**31 - 1))


def primary_rows(
    result: Any, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """J's rows, one per estimand, on the identity scale."""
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
    result = fit_arm("J", frame, fit_seed(replicate))
    sample_frame = frame.drop(columns=[*TRUE_G, *WRONG_G, *RETENTION])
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
    """The primary: J at every replicate of the scenario, or at ``block``'s replicates only (one
    shard of a split run)."""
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
