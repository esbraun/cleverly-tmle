"""X315 safety pilot. S laws and the independent weighted conditional law."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from tests.studies import sparse_arm_support as s
from tests.studies import sparse_arm_support_laws as laws

CELLS = {
    11: "scale_L0.0065_noid",
    12: "scale_rigidQ",
    13: "scale_noise30",
    14: "ladder_n4000",
    15: "scale_L0.0065_id",
    16: "scale_IS",
    17: "A3_ATT",
    21: "A3_0.12",
}
TARGETS = {key: s.BY_NAME[name].estimands for key, name in CELLS.items()} | {22: ("att", "atc")}
WEIGHTED = s.Cell("weighted", {}, TARGETS[22], 400, False, cross_fit=False)
Record = dict[str, Any]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(a, b, what):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-9, equal_nan=False, err_msg=what)


def weighted_truth():
    x, weights = np.polynomial.legendre.leggauss(120)
    p = expit(1.3 * x)
    contrast = (
        sum(expit(0.3 + 0.45 * x + 0.2 * z) - expit(-0.3 + 0.45 * x + 0.2 * z) for z in (-1, 1)) / 2
    )
    return {"att": float(weights @ (contrast * p)), "atc": float(weights @ (contrast * (1 - p)))}


TRUTHS = {key: s.inputs()["truths"][name] for key, name in CELLS.items()} | {22: weighted_truth()}


def check_truths():
    """Compare S's saved values, its quadrature and a scalar normal integral."""

    def normal(mu, v):
        return quad(
            lambda z: expit(mu + np.sqrt(v) * z) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi),
            -np.inf,
            np.inf,
            epsabs=1e-13,
            epsrel=1e-13,
        )[0]

    a, b, c = normal(-0.4, 0.89), normal(0.3, 1.05), normal(0.6, 1.05)
    independent = dict(zip(s.ID3, (b - a, b, a), strict=True))
    independent.update(zip(s.A3E, (a, b, c, b - a, c - a), strict=True))
    independent.update(zip(s.A3_ATT, (b - a, c - a), strict=True))
    for key, name in CELLS.items():
        cell = s.BY_NAME[name]
        require(
            cell.cross_fit == (key <= 15)
            and cell.clustered == (key == 15)
            and cell.learner == "c1"
            and cell.modifier == ("rigid_q" if key == 12 else "none")
            and not cell.control,
            name,
        )
        if key in (17, 21):
            expected = {
                "type": "arm3",
                "k": 30,
                "p_low": 0.03 if key == 17 else 0.12,
                "p_high": 0.2,
                "shift": 0.3,
            }
        else:
            expected = {
                "type": "mix",
                "k": 60 if key == 14 else 120,
                "hi": 0.9,
                "lo": 0.013 if key == 14 else 0.0065,
                "J": 200 if key == 14 else 400,
                "M": 20,
            }
            if key == 13:
                expected["noise"] = 30
        require(cell.law == expected and laws.NODES == 120, name)
        integrated = laws.law_truths(cell.law, {})
        for target in TARGETS[key]:
            require(
                abs(TRUTHS[key][target] - independent[target]) <= 1e-10
                and abs(TRUTHS[key][target] - integrated[target]) <= 1e-10,
                target,
            )
    for target, sign in (("att", 1), ("atc", -1)):

        def integrand(x, sign=sign):
            return (
                expit(sign * 1.3 * x)
                * sum(
                    expit(0.3 + 0.45 * x + 0.2 * z) - expit(-0.3 + 0.45 * x + 0.2 * z)
                    for z in (-1, 1)
                )
                / 2
            )

        require(abs(quad(integrand, -1, 1)[0] - TRUTHS[22][target]) <= 1e-10, target)
    return {str(law): {t: TRUTHS[law][t] for t in names} for law, names in TARGETS.items()}


@dataclass
class Sample:
    law: int
    frame: pd.DataFrame
    cov: list[str]
    p: np.ndarray
    q: np.ndarray

    def fit(self, variant, seed):
        if self.law == 22:
            learner = {"C": np.inf, "solver": "lbfgs", "max_iter": 2000}
            return (
                TMLE(
                    outcome_learner=LogisticRegression(**learner),
                    treatment_learner=LogisticRegression(**learner),
                    random_state=seed,
                    cross_fit=False,
                    simultaneous=False,
                    estimands=TARGETS[22],
                    g_bounds="auto",
                )
                .fit(self.frame, outcome="Y", treatment="A", covariates=self.cov, weights="w")
                .single()
            )
        cell = s.BY_NAME["M1_identity" if variant == "M1" else CELLS[self.law]]
        with s.calibration_control(cell.control, seed):
            return laws.fit(
                cell.law,
                self.frame,
                self.cov,
                estimands=cell.estimands,
                cross_fit=cell.cross_fit,
                clustered=cell.clustered,
                learner=cell.learner,
                random_state=seed,
                modifier=cell.modifier,
            )


def sample(law, rng):
    if law == 22:
        n = 1120
        x = rng.uniform(-1, 1, n)
        z = 2 * rng.binomial(1, 0.5, n) - 1
        w = np.where(rng.binomial(1, 0.5, n), 1.2, 0.8)
        g = expit(1.3 * x)
        a = rng.binomial(1, g)
        q = expit(-0.3 + 0.6 * np.arange(2) + (0.45 * x + 0.2 * z)[:, None])
        y = rng.binomial(1, q[np.arange(n), a])
        frame = pd.DataFrame({"X": x, "Z": z, "w": w, "A": a, "Y": y, "cl": np.arange(n)})
        return Sample(law, frame, ["X", "Z"], np.column_stack([1 - g, g]), q)
    spec = s.BY_NAME[CELLS[law]].law
    frame, cov = laws.draw(spec, rng)
    high = frame.v.to_numpy() == 1
    if law in (17, 21):
        g = np.where(high, 0.2, spec["p_low"])
        p = np.column_stack([(1 - g) / 2, (1 - g) / 2, g])
    else:
        g = np.where(high, 0.9, spec["lo"])
        p = np.column_stack([1 - g, g])
    w = frame[list(laws.COV)].to_numpy()
    q = np.column_stack(
        [
            expit(
                -0.4
                + 0.7 * min(a, 1)
                + 0.8 * w[:, 0]
                - 0.5 * w[:, 1]
                + 0.4 * min(a, 1) * w[:, 3]
                + 0.3 * (a == 2)
            )
            for a in range(p.shape[1])
        ]
    )
    return Sample(law, frame, cov, p, q)
