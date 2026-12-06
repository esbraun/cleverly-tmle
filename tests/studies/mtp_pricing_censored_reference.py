r"""The R ``lmtp`` comparator inputs of ``mtp-pricing-censored``, and a NumPy statement of them.

A reference-only run (``tests/canonical/regenerate.py --reference-only``) re-draws each paired
replicate from its seed and hands R everything the comparator reads.  The record already says
what the comparator checks: R ``lmtp`` 1.5.4 reads the per-node joint ratio this package
computed and the censoring columns, so the paired rows check the censored recursion *given the
ratio* (its risk sets, its fluctuation weights and its influence curve), and they cannot catch a
wrong retention model; the necessity pairs and the exact-law witnesses do that.

**The one ``cleverly`` fit per input.**  The joint ratio carries the learned retention
``P(C_t = 1 | A_t, H_t)`` of the scenario's own fit, so :func:`sample` refits the scenario's
subject on the re-drawn sample (about 0.6 s at n = 2,400) and reads the ratio off it, as
:func:`~tests.studies.canonical_mtp_pricing_censored.pairing_columns` did for the committed run.
The refit must be the committed fit: :func:`sample` compares every refit's estimate and standard
error with ``replicates.parquet`` and refuses the input above :data:`REFIT_TOLERANCE`, because the
learned retention is an L-BFGS fit stopped at sklearn's default tolerance and another BLAS can move
it.  This is the one departure from the X59 rule that a reference input is
built without a subject fit; the X59 studies' supplied mechanisms are known laws, and this one is
a learned factor the record declares the comparator reads.

**What R gets** (``tests/canonical/mtp_pricing_censored/run_study.R`` through
``tests/canonical/lmtp_mtp_censored_adapter.R``):

``W1, L_t, A_t, C_t, Y``
    The natural columns, missing after a unit leaves.  ``lmtp`` fits node ``t`` on the units
    with ``C_t = 1`` and predicts on the units with ``C_{t-1} = 1`` (``R/tmle.R``,
    ``R/sdr.R``), the same risk sets the subject uses.
``shift__<plan>__<t>``
    The plan's value at the observed price (missing exactly where ``A_t`` is).
``ratio__<plan>__<t>``
    The policy's exact price ratio times ``1{C_t = 1} / P(C_t = 1 | A_t, H_t)``, zero once a
    unit has left (Díaz, Williams, Hoffman and Schenck 2023, arXiv v4, Section 3).
``design__mutation``
    The declared mutation of this input (0 for the declared run).

**Why the two sides compute one number.**  The outcome learners are ``lmtp``'s ``SL.glm``
(one learner, so SuperLearner's weight is one): a binomial GLM on the history design at the
last node and least squares before it, which the subject's ``QuasiBinomialGLM`` and
``LinearRegression`` are on a binary and a continuous response.  The ``LTMLE`` rows bound the
logistic submodel at ``lmtp``'s prediction clip (``PRIMARY_ALPHA``).  :func:`lmtp_tmle` and
:func:`lmtp_sdr` restate ``estimate_tmle``, ``estimate_sdr`` and ``theta_dr`` of ``lmtp`` 1.5.4
(source commit ``f04a2b47``) in NumPy; over all 1,000 committed replicates they match the subject
to ``1.2e-12`` in the estimate and ``1.1e-14`` in the standard error
(``tests/unit/test_mtp_pricing_censored_reference.py`` reads a prefix).  So the G1 gate
(estimate and standard error within ``1e-6`` on every paired replicate) applies.

**Mutations** (declared, a smoke step each; :data:`MUTATION_ENV`).  Each changes the supplied
ratio at nodes 2 and 3 only: the adapter's first-node screen (mean within five standard errors
of one, outside any stage) would stop a node-1 mutation before it wrote a parity table.

``drop_censoring_factor``
    Nodes 2 and 3 carry the policy ratio times ``1{C_t = 1}`` without the division by the
    retention: the inverse-censoring weight is missing.  Reading: every ``std_error`` row moves
    by at least ``1e-5`` (the mirror's least move over all 1,000 replicates is ``8.2e-4``).
``swap_censoring_factors``
    Nodes 2 and 3 exchange their retention factors: the right factors at the wrong nodes.
    Reading: every ``ey_regimen`` ``estimate`` row moves by at least ``1e-5`` (least mirror move
    over all 1,000 replicates ``1.15e-4``; the contrasts' moves partly cancel).

Both thresholds are :data:`~tests.studies.evidence.parity.MUTATION_FACTOR` G1 tolerances;
``tests/unit/test_mtp_pricing_censored_reference.py`` holds the mirror's moves to stricter
floors on replicate 0.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from cleverly.interventions.policy import lazy_frame, policy_branches
from tests.studies import mtp_pricing_censored_common as law
from tests.studies import mtp_pricing_common as common
from tests.studies.evidence.parity import ReferenceSample

TAU = law.TAU
#: The mutation environment variable, and the declared mutations (``design__mutation`` codes).
MUTATION_ENV = "CLEVERLY_X77_MUTATION"
MUTATIONS = {"none": 0, "drop_censoring_factor": 1, "swap_censoring_factors": 2}
#: A study module's ``REFERENCE_ENVIRONMENT``.
ENVIRONMENT = {MUTATION_ENV: "none"}
#: ``lmtp``'s prediction clip, before its logistic fluctuation and after it.
Q_CLIP = 1e-5
#: The natural columns R reads, in law P-C's node order.
NATURAL = ("W1", *(f"{v}{t}" for t in range(1, TAU + 1) for v in ("L", "A", "C")), "Y")


def mutation() -> str:
    """The declared mutation this process writes, from :data:`MUTATION_ENV`."""
    name = os.environ.get(MUTATION_ENV, "none") or "none"
    if name not in MUTATIONS:
        raise ValueError(f"{MUTATION_ENV}={name!r} is not a declared mutation: {sorted(MUTATIONS)}")
    return name


def slug(label: str) -> str:
    """The column word of a plan label (``canonical_mtp_pricing.slug``)."""
    return "".join(c if c.isalnum() else "_" for c in label.lower()).strip("_")


def observed(frame: pd.DataFrame) -> np.ndarray:
    """``(n, TAU)``: ``C_t = 1``, with a missing value reading False."""
    return np.column_stack(
        [
            np.nan_to_num(frame[f"C{t}"].to_numpy(dtype=float), nan=0.0) == 1.0
            for t in range(1, TAU + 1)
        ]
    )


def factors(result: Any, label: str, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """``(policy, retention)``, each ``(n, TAU)``, of ``label`` in a fitted subject.

    ``policy`` is the fit's ``node_ratio`` (the exact price ratio at the observed price) and
    ``retention`` the step of its unbounded cumulative mechanism, whose treatment factor is one
    at a continuous node: the learned ``P(C_t = 1 | A_t, H_t)`` where the unit reached node ``t``
    and one elsewhere.
    """
    fitted = result.fits[label]
    if fitted.node_ratio is None:
        raise ValueError(f"the fit of {label!r} kept no node ratio")
    policy = np.asarray(fitted.node_ratio, dtype=float)
    cumulative = np.asarray(fitted.cumulative_unbounded, dtype=float)
    previous = np.column_stack([np.ones(len(frame)), cumulative[:, : TAU - 1]])
    reached = np.column_stack([np.ones(len(frame), dtype=bool), observed(frame)[:, : TAU - 1]])
    step = np.divide(cumulative, previous, out=np.ones_like(cumulative), where=previous > 0.0)
    retention = np.where(reached & (previous > 0.0) & (cumulative > 0.0), step, 1.0)
    return policy, retention


def ratios(result: Any, label: str, frame: pd.DataFrame, name: str = "none") -> np.ndarray:
    """``(n, TAU)`` supplied ratio of ``label`` under the declared mutation ``name``."""
    if name not in MUTATIONS:
        raise ValueError(f"{name!r} is not a declared mutation")
    policy, retention = factors(result, label, frame)
    if name == "drop_censoring_factor":
        retention = retention.copy()
        retention[:, 1:] = 1.0
    elif name == "swap_censoring_factors":
        retention = retention[:, [0, 2, 1]]
    stays = observed(frame)
    return np.where(stays, policy / np.where(stays, retention, 1.0), 0.0)


def shifts(result: Any, frame: pd.DataFrame, label: str) -> np.ndarray:
    """``(n, TAU)`` value the plan assigns at each node's observed price, missing where it is."""
    data = result.data
    plan = common.regimens((label,), TAU)[label]
    out = []
    for time, policy in enumerate(plan.plan, start=1):
        ((probability, branch),) = policy_branches(policy)
        if probability != 1.0:  # pragma: no cover - every plan of law P is deterministic
            raise ValueError(f"plan {label!r} is not deterministic at node {time}")
        natural = frame[f"A{time}"].to_numpy(dtype=float)
        frame_at = lazy_frame(lambda time=time: data.policy_frame(time))
        values = np.asarray(branch.assign(natural, frame_at), dtype=float)
        out.append(np.where(np.isnan(natural), np.nan, values))
    return np.column_stack(out)


def columns(
    result: Any, frame: pd.DataFrame, labels: tuple[str, ...], name: str | None = None
) -> dict[str, np.ndarray]:
    """Every column R reads: the natural data, each plan's shifts and ratios, the mutation."""
    name = mutation() if name is None else name
    out: dict[str, np.ndarray] = {c: frame[c].to_numpy(dtype=float) for c in NATURAL}
    for label in labels:
        word = slug(label)
        shifted = shifts(result, frame, label)
        ratio = ratios(result, label, frame, name)
        for t in range(1, TAU + 1):
            out[f"shift__{word}__{t}"] = shifted[:, t - 1]
        for t in range(1, TAU + 1):
            out[f"ratio__{word}__{t}"] = ratio[:, t - 1]
    out["design__mutation"] = np.full(len(frame), MUTATIONS[name], dtype=float)
    return out


#: The largest gap a refit may show against the committed subject row before :func:`sample`
#: refuses its input.  The committed run's refits match to ``1.2e-12`` on the machine that wrote
#: it; the learned retention is an L-BFGS fit stopped at sklearn's default tolerance, so another
#: BLAS or build can move a refit by more than G1's ``1e-6`` (design review 1, finding 1), and an
#: input from such a refit would fail G1 on ``lmtp``'s account.
REFIT_TOLERANCE = 1e-9


class RefitDrift(RuntimeError):
    """A refit does not reproduce the committed subject row, so its ratio is not the one paired."""


def sample(
    scenario: str,
    n: int,
    replicate: int,
    *,
    draw: Callable[[str, int, int], tuple[pd.DataFrame, Mapping[str, float]]],
    fit: Callable[[pd.DataFrame, str], Any],
    labels: tuple[str, ...],
    estimands: tuple[str, ...],
    committed: Callable[[str, int], Mapping[str, tuple[float, float]]],
) -> ReferenceSample:
    """One replicate's comparator input: the record's draw and its subject fit's ratios.

    ``committed(scenario, replicate)`` gives each estimand's committed ``(estimate, std_error)``.
    The refit must reproduce both within :data:`REFIT_TOLERANCE`, or :class:`RefitDrift` stops
    the input phase before any R time is spent.
    """
    frame, truth = draw(scenario, n, replicate)
    with warnings.catch_warnings():
        # The refit's SparseInfluenceWarning is the committed fit's; it says nothing new here.
        warnings.simplefilter("ignore")
        result = fit(frame, scenario)
    held_rows = committed(scenario, replicate)
    for name in estimands:
        estimate = result[name]
        gap = max(
            abs(float(estimate.psi) - held_rows[name][0]),
            abs(float(estimate.std_error) - held_rows[name][1]),
        )
        if not gap <= REFIT_TOLERANCE:
            raise RefitDrift(
                f"{scenario} replicate {replicate} {name}: the refit differs from the committed "
                f"row by {gap:.3g} (tolerance {REFIT_TOLERANCE:g}); build the inputs where the "
                "committed run's refits reproduce (the brief's fallback)"
            )
    held = columns(result, frame, labels)
    return ReferenceSample(pd.DataFrame(held), {name: float(truth[name]) for name in estimands})


# ---------------------------------------------------------------------------- the NumPy mirror


def _clip(values: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(values, Q_CLIP), 1.0 - Q_CLIP)


def _logistic(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Newton's method for a (fractional) logistic GLM, to machine precision."""
    weights = np.ones(len(y)) if weights is None else weights
    offset = np.zeros(len(y)) if offset is None else offset
    beta = np.zeros(x.shape[1])
    for _ in range(100):
        mean = expit(offset + x @ beta)
        gradient = x.T @ (weights * (y - mean))
        hessian = (x * (weights * mean * (1.0 - mean))[:, None]).T @ x
        step = np.linalg.solve(hessian, gradient)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-14:
            break
    return beta


def _design(
    data: Mapping[str, np.ndarray], time: int, shifted: np.ndarray | None = None
) -> np.ndarray:
    """``lmtp``'s history at node ``time``: ``W1, L_1, A_1, ..., L_t, A_t`` with an intercept."""
    parts = [np.ones(len(data["W1"])), data["W1"]]
    for s in range(1, time + 1):
        parts.append(data[f"L{s}"])
        parts.append(shifted if (s == time and shifted is not None) else data[f"A{s}"])
    return np.column_stack(parts)


def _node_fit(
    data: Mapping[str, np.ndarray], time: int, response: np.ndarray, rows: np.ndarray, last: bool
) -> Callable[[np.ndarray], np.ndarray]:
    x = _design(data, time)[rows]
    if last:
        beta = _logistic(x, response[rows])
        return lambda design: expit(design @ beta)
    beta = np.linalg.lstsq(x, response[rows], rcond=None)[0]
    return lambda design: design @ beta


def _at(data: Mapping[str, np.ndarray]) -> np.ndarray:
    """``(n, TAU + 1)``: reached node ``t`` (column ``t - 1``), i.e. ``C_{t-1} = 1``."""
    stays = np.column_stack(
        [np.nan_to_num(data[f"C{t}"], nan=0.0) == 1.0 for t in range(1, TAU + 1)]
    )
    return np.column_stack([np.ones(len(data["W1"]), dtype=bool), stays])


def lmtp_tmle(
    data: Mapping[str, np.ndarray], shifted: np.ndarray, ratio: np.ndarray
) -> tuple[float, np.ndarray, float]:
    """``lmtp``'s one-fold ``estimate_tmle`` and ``theta_dr``: ``(estimate, eif, plug-in)``."""
    n = len(data["W1"])
    weights = np.cumprod(ratio, axis=1)
    at = _at(data)
    natural = np.full((n, TAU + 1), np.nan)
    under = np.full((n, TAU + 1), np.nan)
    under[:, TAU] = data["Y"]
    pseudo = np.asarray(data["Y"], dtype=float).copy()
    plugin = np.nan
    for time in range(TAU, 0, -1):
        fitted, reached = at[:, time], at[:, time - 1]
        predict = _node_fit(data, time, pseudo, fitted, time == TAU)
        natural[reached, time - 1] = _clip(predict(_design(data, time)[reached]))
        under[reached, time - 1] = _clip(
            predict(_design(data, time, shifted[:, time - 1])[reached])
        )
        if time == 1:
            plugin = float(np.mean(under[:, 0]))
        epsilon = _logistic(
            np.ones((int(fitted.sum()), 1)),
            pseudo[fitted],
            weights=weights[fitted, time - 1],
            offset=logit(natural[fitted, time - 1]),
        )[0]
        pseudo = pseudo.copy()
        pseudo[reached] = _clip(expit(logit(under[reached, time - 1]) + epsilon))
        natural[reached, time - 1] = _clip(expit(logit(natural[reached, time - 1]) + epsilon))
        under[reached, time - 1] = pseudo[reached]
    eif = _eif(weights, under, natural)
    return float(np.mean(under[:, 0])), eif, plugin


def lmtp_sdr(
    data: Mapping[str, np.ndarray], shifted: np.ndarray, ratio: np.ndarray
) -> tuple[float, np.ndarray, float]:
    """``lmtp``'s one-fold ``estimate_sdr`` and ``theta_dr``: ``(estimate, eif, plug-in)``."""
    n = len(data["W1"])
    at = _at(data)
    natural = np.full((n, TAU + 1), np.nan)
    under = np.full((n, TAU + 1), np.nan)
    under[:, TAU] = data["Y"]
    pseudo = np.asarray(data["Y"], dtype=float).copy()
    for time in range(TAU, 0, -1):
        fitted, reached = at[:, time], at[:, time - 1]
        predict = _node_fit(data, time, pseudo, fitted, time == TAU)
        natural[reached, time - 1] = predict(_design(data, time)[reached])
        under[reached, time - 1] = predict(_design(data, time, shifted[:, time - 1])[reached])
        weights = np.cumprod(ratio[:, time - 1 :], axis=1)
        pseudo = _eif(weights, under[:, time - 1 :], natural[:, time - 1 :])
    return float(np.mean(pseudo)), pseudo, float(np.mean(under[:, 0]))


def _eif(weights: np.ndarray, under: np.ndarray, natural: np.ndarray) -> np.ndarray:
    """``R/eif.R``: weighted residuals summed with ``na.rm = TRUE``, plus the first prediction."""
    residuals = under[:, 1:] - natural[:, :-1]
    if np.any((weights != 0.0) & np.isnan(residuals)):
        raise ValueError("a residual with a nonzero weight is missing")
    return np.nansum(weights * residuals, axis=1) + under[:, 0]


def mirror(
    frame: pd.DataFrame, labels: tuple[str, ...], estimator: str, contrast_of: str
) -> dict[str, tuple[float, float]]:
    """``estimand -> (estimate, standard error)`` the R runner should report, from its input.

    ``frame`` is a :func:`sample` frame; ``contrast_of`` is the plan every contrast subtracts.
    The standard error is R's ``sd(eif) / sqrt(n)``.
    """
    engine = {"ltmle": lmtp_tmle, "sdr": lmtp_sdr}[estimator]
    data = {c: frame[c].to_numpy(dtype=float) for c in NATURAL}
    fits = {}
    for label in labels:
        word = slug(label)
        shifted = frame[[f"shift__{word}__{t}" for t in range(1, TAU + 1)]].to_numpy(dtype=float)
        ratio = frame[[f"ratio__{word}__{t}" for t in range(1, TAU + 1)]].to_numpy(dtype=float)
        fits[label] = engine(data, shifted, ratio)
    n = len(frame)
    out: dict[str, tuple[float, float]] = {}
    for label, (estimate, eif, _) in fits.items():
        out[f"ey_regimen[{label}]"] = (estimate, float(np.std(eif, ddof=1) / np.sqrt(n)))
        if label != contrast_of:
            base_estimate, base_eif, _ = fits[contrast_of]
            out[f"ate_regimen[{label} vs {contrast_of}]"] = (
                estimate - base_estimate,
                float(np.std(eif - base_eif, ddof=1) / np.sqrt(n)),
            )
    return out
