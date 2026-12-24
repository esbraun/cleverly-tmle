"""Registered generators with fresh diagnostic keys and measured-row population truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from tests.studies import _case_control_known_prevalence_law as cc
from tests.studies import _two_phase_tmle_law as cohort
from tests.studies import canonical_multi_arm_tmle as multi
from tests.studies import multi_arm_common as common
from tests.studies import omitted_variable_bound_plugin as ovb

UNBALANCED = "binary_unbalanced"
ROUTES = {
    1: ("design_i_j1",),
    2: ("design_i_j3",),
    3: ("augmented_declared", "augmented_parametric", "augmented_booster"),
    4: (multi.SCENARIO,),
    5: (UNBALANCED,),
}


@dataclass(frozen=True)
class Sample:
    frame: pd.DataFrame
    truth: dict[str, float]
    p: np.ndarray
    q: np.ndarray
    outcome: np.ndarray
    measured: np.ndarray

    def selection_inputs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.p[:, 0], self.frame["A"].to_numpy() == 0, self.frame["w"].to_numpy()


def population(law: int, frame: pd.DataFrame, truth: dict[str, float]) -> Sample:
    """Align to fitted columns. Leave every unmeasured row undefined, even if filled."""
    mask = frame["C"].to_numpy() == 1 if law == 3 else np.ones(len(frame), dtype=bool)
    measured = frame.loc[mask]
    w1, w2 = measured["W1"].to_numpy(), measured["W2"].to_numpy()
    if law == 4:
        process = common.law()
        order = [process.labels.index(label) for label in common.LABELS]
        w = measured[list(process.covariate_names)].to_numpy()
        prior = process.probabilities(w)[:, order]
        means = np.column_stack([process.outcome_mean(w, i) for i in order])
    else:
        if law == 5:
            w3, w4 = measured["W3"].to_numpy(), measured["W4"].to_numpy()
            g = expit(ovb.UNBALANCED_INTERCEPT + 0.3 * w1 - 0.2 * w2 + 0.1 * w3)
            base = 2 + w1 + 0.5 * w2 - 0.8 * w3 + 0.4 * w4
            means = np.column_stack([base, base + 1.5])
        else:
            treatment, outcome, gamma = (
                (cohort.case_treatment, cohort.case_outcome, cohort.CASE_GAMMA)
                if law == 3
                else (cc.treatment, cc.outcome, cc.GAMMA)
            )
            g = treatment(w1, w2)
            means = np.column_stack([outcome(gamma, a, w1, w2) for a in (0, 1)])
        prior = np.column_stack([1 - g, g])
    posterior = prior
    if law in (1, 2, 3):
        likelihood = np.where(measured["Y"].to_numpy()[:, None] == 1, means, 1 - means)
        joint = prior * likelihood
        posterior = joint / joint.sum(axis=1, keepdims=True)

    def expand(values: np.ndarray) -> np.ndarray:
        full = np.full((len(frame), values.shape[1]), np.nan)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite truth on a measured row")
        full[mask] = values
        return full

    return Sample(frame, truth, expand(prior), expand(posterior), expand(means), mask)


def draw(law: int, seed: int) -> Sample:
    route = ROUTES[law][0]
    if law in (1, 2):
        frame, truth = cc.draw(route, cc.N1, seed), cc.TRUTH
    elif law == 3:
        frame, truth = cohort.draw("case_cohort", 4000, seed), {"ate": cohort.CASE_TRUTH}
    elif law == 4:
        frame, truth = multi.draw_from_seed(route, multi.PRIMARY_N, seed)
    else:
        frame, truth = ovb.draw_from_seed(route, ovb.PRIMARY_N, seed)
    return population(law, frame, truth)
