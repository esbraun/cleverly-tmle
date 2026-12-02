"""The Deep LTMLE seam stub and a small survival law, for the joint path's tests.

The stub replaces the per-fold network call of :mod:`cleverly.longitudinal.joint`
(:func:`~cleverly.longitudinal.joint.fit_networks`) by the shipped fit's own numbers, written in
the heads' convention: the untargeted stitched initial of each regimen and horizon as the
regimen-pass sequential mean, :math:`P(A_t = 1 \\mid H_t)` as the treatment head and
:math:`P(C_t = 0)` as the censoring head, at the rows each fold holds out.  The stub's output
then passes through the joint path's stitching, the ``1 - c`` flip and the read positions, so
``LTMLE(joint_learner=...)`` with the stub reproduces the shipped ``LTMLE`` exactly when the
seam is right.  It is a test double and needs no PyTorch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cleverly.learners.torch.transformer import JointPredictions

__all__ = [
    "REGIMENS",
    "StubNetwork",
    "fit_kwargs",
    "shipped_stub",
    "simulate",
]

#: Always treat and never treat.
REGIMENS = {"always": 1, "never": 0}


def simulate(n: int, *, n_nodes: int = 3, seed: int = 0, censor: bool = True) -> pd.DataFrame:
    """A survival panel with persistent treatment, censoring, and ``f(W)`` in ``g`` and ``Q``.

    The S-c law of roadmap X94 at ``n_nodes`` nodes.
    """
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1, 1, (n, 3))
    f = w[:, 0] ** 2 - 1 / 3
    cols: dict[str, Any] = {"W1": w[:, 0], "W2": w[:, 1], "W3": w[:, 2]}
    covariate = np.zeros(n)
    arm = np.zeros(n)
    alive = np.ones(n, dtype=bool)
    observed = np.ones(n, dtype=bool)
    for t in range(1, n_nodes + 1):
        cov = 0.5 * covariate - 0.3 * arm + 0.3 * w[:, 1] + rng.normal(size=n)
        lp = (
            0.5 * np.tanh(cov) + 2.5 * f
            if t == 1
            else -2.0 + 4.0 * arm + 0.5 * np.tanh(cov) + 0.5 * f
        )
        treated = (rng.uniform(size=n) < 1 / (1 + np.exp(-lp))).astype(float)
        censored = (
            rng.uniform(size=n) < 1 / (1 + np.exp(-(-3.0 + 0.4 * w[:, 2] ** 2)))
            if censor
            else np.zeros(n, dtype=bool)
        )
        ly = -2.6 + 0.4 * cov + 0.3 * cov**2 + 1.5 * f + treated * (-0.5 + 2.0 * f) + 0.2 * t
        event = (rng.uniform(size=n) < 1 / (1 + np.exp(-ly))).astype(float)
        live = alive & observed
        cols[f"L{t}"] = np.where(live, cov, np.nan)
        cols[f"A{t}"] = np.where(live, treated, np.nan)
        stay = live & ~censored
        if censor:
            cols[f"C{t}"] = np.where(live, stay.astype(float), np.nan)
        outcome = np.where(stay, event, np.nan)
        cols[f"Y{t}"] = np.where(~alive & observed, 1.0, outcome)
        observed = observed & ~(live & censored)
        alive = alive & ~(stay & (event == 1))
        covariate, arm = cov, treated
    return pd.DataFrame(cols)


def fit_kwargs(n_nodes: int = 3, *, censor: bool = True) -> dict[str, Any]:
    """The column keywords of :func:`simulate`'s frame."""
    nodes = range(1, n_nodes + 1)
    return {
        "outcome": [f"Y{t}" for t in nodes],
        "treatment": [f"A{t}" for t in nodes],
        "baseline": ["W1", "W2", "W3"],
        "time_varying": [[f"L{t}"] for t in nodes],
        "censoring": [f"C{t}" for t in nodes] if censor else None,
    }


@dataclass
class StubNetwork:
    """What the joint path reads from a fitted network besides its predictions."""

    training_record: Any = None


def shipped_stub(
    shipped: Any,
    *,
    flip: bool = True,
    treatment_shift: int = 0,
    constant_value: float | None = None,
    overwritten: list[int] | None = None,
) -> Callable[..., list[tuple[Any, Any, StubNetwork, JointPredictions]]]:
    """A replacement of ``fit_networks`` that returns ``shipped``'s numbers in the heads' form.

    Parameters
    ----------
    shipped : LongitudinalResult
        A cross-fitted shipped ``LTMLE`` fit on the same data, regimens, horizons and folds.
    flip : bool
        Write the censoring head as ``P(C_t = 0)``; ``False`` writes the retention instead, a
        mutation that the ``1 - c`` flip then gets wrong.
    treatment_shift : int
        Read the treatment factor of node ``t + shift``: a mutation of the read position.
    constant_value : float or None
        On the held-out rows of a fold whose shipped target was constant at a node, predict
        this value instead of the shipped constant, as a network would.  The joint path must
        then overwrite it with the fold's constant.
    overwritten : list of int or None
        Receives the number of entries ``constant_value`` replaced, so a test can tell that
        the stub moved something.
    """
    mechanism = shipped.repeats[0].mechanism
    fits = shipped.repeats[0].fits

    def fit_networks(
        data: Any,
        plans: Sequence[Any],
        horizons: Sequence[int],
        *,
        folds: Any,
        learner: Any,
        scaler: Any,
        learner_seed: Any = None,
        n_jobs: int = 1,
    ) -> list[tuple[Any, Any, StubNetwork, JointPredictions]]:
        n, n_nodes = data.n, data.n_times
        q = np.full((len(plans), len(horizons), n, n_nodes), 0.5)
        constant: list[tuple[int, int, int, tuple[int, ...]]] = []
        for r, plan in enumerate(plans):
            for h, horizon in enumerate(horizons):
                fit = next(
                    f
                    for f in fits.values()
                    if f.regimen.label == plan.label and f.horizon == horizon
                )
                for step in fit.steps:
                    q[r, h, :, step.time - 1] = step.initial
                    if step.constant_folds:
                        constant.append((r, h, step.time, tuple(step.constant_folds)))
        shift = treatment_shift
        nodes = [min(max(t + shift, 1), n_nodes) for t in range(1, n_nodes + 1)]
        treated = np.column_stack([mechanism.treatment_observed[t - 1][:, 1] for t in nodes])
        treated_regimen = np.stack(
            [
                np.column_stack(
                    [
                        np.where(
                            np.nan_to_num(plan.values[:, t - 1]) == 1.0,
                            mechanism.treatment[t - 1][plan.label],
                            1.0 - mechanism.treatment[t - 1][plan.label],
                        )
                        for t in nodes
                    ]
                )
                for plan in plans
            ]
        )
        if data.censoring_names:
            retention = np.column_stack(list(mechanism.censoring_observed))
            retention_regimen = np.stack(
                [
                    np.column_stack([mechanism.censoring[t][plan.label] for t in range(n_nodes)])
                    for plan in plans
                ]
            )
        else:
            retention = np.ones((n, n_nodes))
            retention_regimen = np.ones((len(plans), n, n_nodes))
        censoring = 1.0 - retention if flip else retention
        censoring_regimen = 1.0 - retention_regimen if flip else retention_regimen
        out = []
        for fold, (train, test) in enumerate(folds, start=1):
            q_fold = q
            if constant_value is not None:
                q_fold = q.copy()
                for r, h, time, constant_folds in constant:
                    if fold in constant_folds:
                        q_fold[r, h, test, time - 1] = constant_value
                        if overwritten is not None:
                            overwritten.append(len(test))
            out.append(
                (
                    train,
                    test,
                    StubNetwork(),
                    JointPredictions(
                        q_observed=q_fold[:, :, test],
                        q_regimen=q_fold[:, :, test],
                        treatment=treated[test],
                        censoring=censoring[test],
                        treatment_regimen=treated_regimen[:, test],
                        censoring_regimen=censoring_regimen[:, test],
                    ),
                )
            )
        return out

    return fit_networks
