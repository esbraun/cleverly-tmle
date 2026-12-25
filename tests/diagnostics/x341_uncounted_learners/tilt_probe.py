# ruff: noqa: E402 (the thread limits and the arguments are set before the numerical imports)
"""X341: the tilted interval of `ey1` under boosting or forests, from X328's `tilt_probe.py`.

Run in a cleverly-tmle checkout and venv: PYTHONPATH=. python tilt_probe.py OUT.csv SECONDS JOBS FOLDS N P
FOLDS is 0 (in sample) or 10 (stacked cross-fitting). The law is that of `missingness-tilt-inference`
(tests/studies/missingness_tilt_law.py), with P - 2 noise covariates that every nuisance also fits.
All three nuisances take the same learner: boosting, or a forest with LEARNER=forest. `drift` is the
error of `ey1` less the sample mean of its exact influence curve.
"""

import os
import sys
import time
import warnings

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.ensemble._hist_gradient_boosting import binning

from cleverly.estimators import TMLE
from cleverly.sensitivity import missingness_tilt

_thresholds = binning._find_binning_thresholds


def _fast_thresholds(col_data, max_bins, sample_weight=None):
    if sample_weight is not None and np.ptp(sample_weight) == 0:
        sample_weight = None
    return _thresholds(col_data, max_bins, sample_weight)


binning._find_binning_thresholds = _fast_thresholds


def boosting():
    if os.environ.get("LEARNER") == "forest":
        return RandomForestClassifier(100, min_samples_leaf=20, random_state=0)
    return HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, max_leaf_nodes=7, random_state=0
    )


from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures

from tests.studies import missingness_tilt_law as law

OUT, SECONDS, JOBS = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
FOLDS, N, P = (int(item) for item in sys.argv[4:7])
PAIRS = os.environ.get("PAIRS") == "1"
GAMMAS = (-1.0, 1.0, 2.0)
TRUTH = {gamma: law.truths(gamma)["ey1"] for gamma in GAMMAS}


def with_product(x):
    """The design (A first, then W) with the product of A and W1."""
    x = np.asarray(x, dtype=float)
    return np.column_stack([x, x[:, 0] * x[:, 1]])


def one(seed):
    frame = law.sample(N, 328_000_000 + seed)
    noise = np.random.default_rng([3282, seed, N, P]).normal(size=(N, P - 2))
    names = [f"X{i}" for i in range(P - 2)]
    frame = pd.concat([frame, pd.DataFrame(noise, columns=names)], axis=1)

    logistic = boosting

    options = {"cross_fit": False} if FOLDS == 0 else {"cross_fit": True, "n_folds": FOLDS}
    PolynomialFeatures(
        2, interaction_only=True, include_bias=False
    ) if PAIRS else FunctionTransformer(with_product)
    outcome = logistic()
    result = (
        TMLE(
            estimands=("ey1",),
            outcome_learner=outcome,
            treatment_learner=logistic(),
            missingness_learner=logistic(),
            random_state=seed,
            **options,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2", *names], delta="Delta")
        .single()
    )
    table = missingness_tilt(result, list(GAMMAS), estimands=["ey1"])
    data = pd.DataFrame(table.to_frame()) if hasattr(table, "to_frame") else table.frame
    w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
    a, seen = frame["A"].to_numpy() == 1, frame["Delta"].to_numpy() == 1
    y = np.where(seen, frame["Y"].to_numpy(dtype=float), 0.0)
    g, pi, q = law.propensity(w1, w2), law.response(1.0, w1, w2), law.outcome(1.0, w1, w2)
    rows = []
    for gamma in GAMMAS:
        h = expit(logit(q) + gamma)
        slope = pi + (1 - pi) * h * (1 - h) / (q * (1 - q))
        phi = (
            a * seen / (g * pi) * slope * (y - q)
            + a / g * (q - h) * (seen - pi)
            + pi * q
            + (1 - pi) * h
            - TRUTH[gamma]
        )
        row = data[np.isclose(data["gamma"], gamma)].iloc[0]
        rows.append(
            {
                "folds": FOLDS,
                "pairs": PAIRS,
                "n": N,
                "p": P,
                "seed": seed,
                "gamma": gamma,
                "drift": row["psi"] - TRUTH[gamma] - phi.mean(),
                "sd": phi.std() / np.sqrt(N),
                "covered": float(row["ci_lower"] <= TRUTH[gamma] <= row["ci_upper"]),
                "status": result["ey1"].support.label,
                "licensed": ("ey1", gamma) not in table.descriptive,
            }
        )
    return rows


if __name__ == "__main__":
    start, seed, rows = time.time(), int(os.environ.get("FIRST_SEED", "0")), []
    with Pool(JOBS) as pool:
        while time.time() - start < SECONDS:
            for found in pool.imap_unordered(one, range(seed, seed + JOBS)):
                rows += found
            seed += JOBS
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("tilt", FOLDS, N, P, "draws", seed, "seconds", round(time.time() - start))
