"""Fixed designs for the interval screen. No randomness at import."""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import DRTMLE, TMLE

# Size, share, treatment probability, baseline, treated risk there, declared.
THIN = {
    "empty": (1200, 0.08, 0.01, 0.1, 0.65, True),
    "high": (6000, 0.04, 0.01, 0.1, 0.65, False),
    "low": (6000, 0.04, 0.01, 0.1, 0.35, False),
    "two": (4000, 0.021, 0.015, 0.05, 0.85, True),
    "tiny": (6000, 0.004, 0.003, 0.015, 0.85, False),
    "one": (4000, 0.01, 0.02, 0.05, 0.85, True),
    "weak": (2000, 0.05, 0.03, 0.1, 0.5, True),
}
BLIND = {"outside30": (30000, 0.8, 0.09, 0.2, 0.9), "outside40": (40000, 0.75, 0.094, 0.1, 0.8)}
PAIR = "ate[1.0 vs 0.0]"


class Chances(ClassifierMixin, BaseEstimator):
    """The covariates supply the treatment chances before bounding."""

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        x = np.asarray(X)
        if x.shape[1] == 1:
            return np.column_stack((1 - x[:, 0], x[:, 0]))
        return np.column_stack((x[:, :2], 1 - x[:, :2].sum(axis=1)))


def _discrete(law, rng):
    if law == "grid":
        x = np.repeat([0.04, 0.09, 0.1], [50, 12000, 8000])
        a = np.zeros(len(x), int)
        y = rng.integers(2, size=len(x))
        for p, k, j in ((0.04, 2, 1), (0.09, 1080, 854), (0.1, 800, 76)):
            rows = np.flatnonzero(x == p)[:k]
            a[rows] = 1
            y[rows] = 0
            y[rows[:j]] = 1
        return {"X": x}, a, y
    if law == "opposite":
        n = 10000
        c = rng.integers(2, size=n)
        low = 0.1 - 1.2 / np.sqrt(n)
        x = np.where(c == 0, 0.1, low)
        z = np.where(c == 0, low, 0.1)
        u = rng.random(n)
        a = np.where(u < x, 0, np.where(u < x + z, 1, 2))
        return (
            {"X": x, "Z": z, "V": np.full(n, 0.9 - low)},
            a,
            rng.binomial(1, np.where(a < 2, 0.75 - 0.5 * c, 0.5)),
        )
    if law == "cancel":
        cell = rng.choice(3, 20050, p=np.array([50, 12000, 8000]) / 20050)
        x = np.array([0.04, 0.09, 0.1])[cell]
        risk = np.array([0.5, 0.8, 0.095])[cell]
    else:
        n, share, p, left, right = (
            (20000, 0.04, 0.00125, 0.5, 0.5) if law == "sound" else BLIND[law]
        )
        cell = rng.random(n) < share
        x = np.where(cell, p, 0.1)
        risk = np.where(cell, left, right)
    a = rng.binomial(1, x)
    return {"X": x}, a, rng.binomial(1, np.where(a, risk, 0.5))


def fit_law(law, rng, seed):
    name = "ey1"
    method = TMLE
    settings = {"cross_fit": False, "random_state": seed}
    design = {}
    if law in ("grid", "opposite", "cancel", "sound", *BLIND):
        features, a, y = _discrete(law, rng)
        if law == "opposite":
            name = PAIR
        settings.update(
            outcome_by_arm=True,
            outcome_learner=DummyClassifier(),
            treatment_learner=Chances(),
            g_bounds=(0.1, 0.9),
            calibrate_propensity=False,
        )
    else:
        settings.update(
            outcome_learner=LogisticRegression(C=1e6, max_iter=2000),
            treatment_learner=LogisticRegression(C=1e6, max_iter=2000),
        )
        if law in THIN:
            n, share, p, b, r, known = THIN[law]
            x = rng.binomial(1, share, n)
            g = np.where(x, p, 0.5)
            a = rng.binomial(1, g)
            y = rng.binomial(1, np.where(x * a, r, b))
            settings.update(g_bounds=(0.005, 0.995) if known else (0.05, 0.95))
            if known:
                design["treatment_probabilities"] = g
                settings.pop("treatment_learner")
        else:
            name = {
                "small": "ey1",
                "mean": "ey1",
                "ate": "ate",
                "att": "att",
                "rr": "rr",
                "ten": "ate",
                "three": PAIR,
                "dr": "ate",
                "poor": "ey1",
                "poor_ate": "ate",
            }[law]
            n = {"small": 200, "dr": 400}.get(law, 1000)
            x = rng.normal(size=n)
            slope = 2 if law.startswith("poor") else 0.5
            a = (
                rng.choice(3, n, p=[0.5, 0.3, 0.2])
                if law == "three"
                else rng.binomial(1, expit(slope * x))
            )
            y = rng.binomial(1, expit(0.5 * x - 1))
            if law == "ten":
                settings.update(cross_fit=True, n_folds=10)
            if law == "dr":
                method = DRTMLE
                settings.update(
                    cross_fit=True,
                    n_folds=5,
                    reduced_outcome_learner=LinearRegression(),
                    reduced_mechanism_residual_learner=LinearRegression(),
                )
        features = {"X": x}
    frame = pd.DataFrame(features).assign(A=a, Y=y.astype(float))
    fit = (
        method(estimands=("ate" if name == PAIR else name,), **settings)
        .fit(frame, outcome="Y", treatment="A", covariates=list(features), **design)
        .single()
    )
    return fit, name
