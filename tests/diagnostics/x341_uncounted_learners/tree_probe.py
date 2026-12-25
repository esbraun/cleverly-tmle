# ruff: noqa: E402 (the thread limits and the arguments are set before the numerical imports)
"""X341: the plain omitted-variable limits under tree and boosting learners.

Run in a cleverly-tmle venv, from its root:
    PYTHONPATH=. python tree_probe.py OUT.csv CELL LEARNER N DRAWS SEED JOBS
CELL is a cell of the study `ovb-limit-plain`, which gives the law, the outcome and the folds.
Each draw is fitted twice in the same folds: with LEARNER, and with the true nuisance functions.
`shift` is an end less that of the second fit, over its standard error. The first-order noise
cancels, so few draws give the bias that the learner adds. `end` `point` is the estimate itself.
"""

import os
import sys
import warnings

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.ensemble._hist_gradient_boosting import binning
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError
from tests.studies import ovb_limit_plain as s

# scikit-learn's weighted percentile takes 90% of a boosting fit. With equal weights, its own
# unweighted branch gives the same bins (checked: identical predictions).
_thresholds = binning._find_binning_thresholds


def _fast_thresholds(col_data, max_bins, sample_weight=None):
    if sample_weight is not None and np.ptp(sample_weight) == 0:
        sample_weight = None
    return _thresholds(col_data, max_bins, sample_weight)


binning._find_binning_thresholds = _fast_thresholds

OUT, CELL, KIND = sys.argv[1:4]
N, DRAWS, SEED, JOBS = map(int, sys.argv[4:8])
SPEC = s.CELLS[CELL]
CONTINUOUS = SPEC.family == "gaussian"
TRUTH = s.truth(CELL)


class TrueOutcome(RegressorMixin, BaseEstimator):
    def fit(self, x, y, sample_weight=None):
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        mean = s.outcome_mean(SPEC.family, x[:, 0], s.indices(x[:, 1:], adaptive=SPEC.adaptive)[1])
        low, high = s.Q_BOUNDS if CONTINUOUS else (0.0, 1.0)  # the package fits on the unit scale
        return (mean - low) / (high - low)


class TrueClass(ClassifierMixin, BaseEstimator):
    def __init__(self, outcome=False):
        self.outcome = outcome

    def fit(self, x, y, sample_weight=None):
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, x):
        x = np.asarray(x, dtype=float)
        if self.outcome:
            p = TrueOutcome().predict(x)
        else:
            p = s.propensity(s.indices(x, adaptive=SPEC.adaptive)[0])
        return np.column_stack([1.0 - p, p])


def learners(kind):
    glm_q = LinearRegression() if CONTINUOUS else LogisticRegression(C=np.inf, max_iter=3000)
    glm_g = LogisticRegression(C=np.inf, max_iter=3000)
    boost = {"max_iter": 100, "learning_rate": 0.05, "max_leaf_nodes": 7, "random_state": 0}
    forest = {"n_estimators": 100, "min_samples_leaf": 20, "random_state": 0}
    trees_q = HistGradientBoostingRegressor if CONTINUOUS else HistGradientBoostingClassifier
    bag_q = RandomForestRegressor if CONTINUOUS else RandomForestClassifier
    return {
        "true": (TrueOutcome() if CONTINUOUS else TrueClass(True), TrueClass()),
        "glm": (glm_q, glm_g),
        "boost": (trees_q(**boost), HistGradientBoostingClassifier(**boost)),
        "boost_g": (glm_q, HistGradientBoostingClassifier(**boost)),
        "boost_q": (trees_q(**boost), glm_g),
        "boost_default": (
            trees_q(random_state=0),
            HistGradientBoostingClassifier(random_state=0),
        ),
        "forest": (bag_q(**forest), RandomForestClassifier(**forest)),
        "forest_g": (glm_q, RandomForestClassifier(**forest)),
        "library": (None, None),
    }[kind]


def fit(kind, frame, r):
    q, g = learners(kind)
    options = {"q_bounds": s.Q_BOUNDS} if CONTINUOUS else {}
    return (
        TMLE(
            outcome_learner=q,
            treatment_learner=g,
            estimands=s.ESTIMANDS,
            simultaneous=False,
            random_state=r,
            cross_fit=True,
            n_folds=SPEC.folds,
            **options,
        )
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


def one(r):
    frame = s.draw(CELL, N, 10**6 * SEED + r)
    try:
        fits = {k: fit(k, frame, r) for k in ("true", KIND)}
    except Exception as error:  # counted by the reader
        return [{"draw": r, "failed": repr(error)[:55]}]
    alpha, q = s.nuisance_errors(CELL, frame, fits[KIND])
    shared = {"draw": r, "failed": "", "err_alpha": alpha, "err_q": q}
    rows = []
    for e in s.ESTIMANDS:
        psi, scale = TRUTH[e]
        ref, own = fits["true"][e], fits[KIND][e]
        for name, k in (("true", ref), ("learner", own)):
            shared[f"sup_{name}"] = k.support.label == "supported"
        z = 1.6448536269514722
        for side, end in ((-1, "lower"), (1, "upper")):
            rows.append(
                dict(
                    shared,
                    estimand=e,
                    strength="none",
                    end=end,
                    shift=(own.psi - ref.psi) / ref.std_error,
                    error=(own.psi - psi) / own.std_error,
                    se=own.std_error / ref.std_error,
                    covered=side * (own.psi + side * z * own.std_error - psi) >= 0,
                    covered_true=side * (ref.psi + side * z * ref.std_error - psi) >= 0,
                )
            )
        for strength in ("default", "measured"):
            S = s.strength_of(strength)
            try:
                b0, b1 = (s.package_limit(fits[k], e, strength, 0.95) for k in ("true", KIND))
                limits = [(b.ci_lower, b.ci_upper) for b in (b0, b1)]
            except CapabilityError as error:
                rows.append(dict(shared, estimand=e, strength=strength, failed=repr(error)[:55]))
                continue
            for i, (side, end) in enumerate(((-1, "lower"), (1, "upper"))):
                target = psi + side * S * scale
                p0, p1 = getattr(b0, end), getattr(b1, end)
                se0, se1 = (abs(l[i] - p) / z for l, p in ((limits[0], p0), (limits[1], p1)))
                rows.append(
                    dict(
                        shared,
                        estimand=e,
                        strength=strength,
                        end=end,
                        shift=(p1 - p0) / se0,
                        error=(p1 - target) / se1,
                        se=se1 / se0,
                        covered=side * (limits[1][i] - target) >= 0,
                        covered_true=side * (limits[0][i] - target) >= 0,
                        licensed=b1.limit_reading.licensed,
                    )
                )
    return rows


if __name__ == "__main__":
    first = not os.path.exists(OUT)
    with Pool(JOBS) as pool:
        for i, rows in enumerate(pool.imap_unordered(one, range(DRAWS))):
            d = pd.DataFrame(rows).assign(cell=CELL, learner=KIND, n=N, seed=SEED)
            cols = [
                "cell",
                "learner",
                "n",
                "seed",
                "draw",
                "failed",
                "estimand",
                "strength",
                "end",
                "shift",
                "error",
                "se",
                "covered",
                "covered_true",
                "licensed",
                "err_alpha",
                "err_q",
                "sup_true",
                "sup_learner",
            ]
            d.reindex(columns=cols).to_csv(
                OUT, mode="a", header=first and i == 0, index=False, float_format="%.5g"
            )
