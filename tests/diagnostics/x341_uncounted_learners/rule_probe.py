# ruff: noqa: E402 (the thread limits and the arguments are set before the numerical imports)
"""X341: the omitted-variable ends of a learned rule under boosting, from X328's `ovb_drift.py`.

Run in a cleverly-tmle venv: SIGNAL=2 python rule_probe.py OUT.csv SECONDS JOBS rule moderate 3000 2
The law is binary with a positive effect everywhere, but a boosted rule leaves some rows untreated. So
each fit is scored against its own fold rules, read on its rows: the value that they lose is taken off
E Q(1, W), and the scale is the mean over the folds. The curve reads each row's own-fold rule and the norm
of that fold. Both nuisances are boosted. `drift` is the error of the center of a limit, the estimate plus or
minus the strength times the fold-norm scale, less the sample mean of its exact influence curve,
and `own` is that of the estimate.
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
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble._hist_gradient_boosting import binning

from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError
from cleverly.interventions import LearnedRule, Static, Stochastic
from cleverly.interventions.learned import fold_rules
from cleverly.sensitivity import omitted_variable as ov

_thresholds = binning._find_binning_thresholds


def _fast_thresholds(col_data, max_bins, sample_weight=None):
    if sample_weight is not None and np.ptp(sample_weight) == 0:
        sample_weight = None
    return _thresholds(col_data, max_bins, sample_weight)


binning._find_binning_thresholds = _fast_thresholds


def boosting():
    return HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, max_leaf_nodes=7, random_state=0
    )


from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

OUT, SECONDS, JOBS, FIT, OVERLAP = (
    sys.argv[1],
    float(sys.argv[2]),
    int(sys.argv[3]),
    sys.argv[4],
    sys.argv[5],
)
PAIRS = os.environ.get("PAIRS") == "1"
N, P = int(sys.argv[6]), int(sys.argv[7])
SCALE = {"moderate": 1.0, "weak": 2.0}[OVERLAP]
B = SCALE * np.array([0.4, -0.3, 0.2, 0.0])
C = np.array([0.5, -0.4, 0.0, 0.3])
SIGNAL = int(os.environ.get("SIGNAL", "4"))
assert P >= SIGNAL, "the law needs its signal covariates"
B, C = B * (np.arange(4) < SIGNAL), C * (np.arange(4) < SIGNAL)
STRENGTHS = ((0.03, 0.03), (0.3, 0.2))
# Parameter: its weights on the arms (0, 1).
TARGETS = {
    "rule": {"ey_learned_rule[learned rule]": (0.0, 1.0)},
    "regime": {"ey_regime[coin]": (0.3, 0.7), "ate_regime[coin vs always]": (0.3, -0.3)},
}[FIT]


def risk(a, eta):
    return expit(-0.5 + 0.8 * a + eta)


def truths(nodes=100):
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / w.sum()
    u, v = np.meshgrid(x, x, indexing="ij")
    omega = np.outer(w, w).ravel()
    z = np.linalg.cholesky(np.array([[B @ B, B @ C], [B @ C, C @ C]])) @ np.vstack(
        [u.ravel(), v.ravel()]
    )
    g, q0, q1 = expit(-0.4 + z[0]), risk(0, z[1]), risk(1, z[1])
    s2 = omega @ (g * q1 * (1 - q1) + (1 - g) * q0 * (1 - q0))
    return {
        k: (omega @ (a * q0 + b * q1), s2, omega @ (a**2 / (1 - g) + b**2 / g))
        for k, (a, b) in TARGETS.items()
    }


TRUTH = truths()


def one(seed):
    rng = np.random.default_rng([3281, seed, N, P, int(SCALE)])
    w = rng.normal(size=(N, P))
    treat, eta = w[:, :4] @ B[:P], w[:, :4] @ C[:P]
    g = expit(-0.4 + treat)
    a = rng.binomial(1, g).astype(float)
    q = risk(a, eta)
    y = rng.binomial(1, q).astype(float)
    frame = pd.DataFrame(w, columns=[f"W{i}" for i in range(P)]).assign(A=a, Y=y)

    logistic = boosting

    outcome = logistic()
    if PAIRS:
        outcome = make_pipeline(
            PolynomialFeatures(2, interaction_only=True, include_bias=False), outcome
        )
    if FIT == "rule":
        options = {"learned_rule": LearnedRule(), "n_folds": 10, "cv_evaluation": True}
    else:
        coin = Stochastic(
            lambda x: np.tile([0.3, 0.7], (len(x), 1)), name="coin", density_kind="known"
        )
        options = {
            "interventions": [Static(1, name="always"), Static(0, name="never"), coin],
            "cross_fit": False,
        }
    result = (
        TMLE(
            outcome_learner=outcome,
            treatment_learner=logistic(),
            simultaneous=False,
            random_state=seed,
            **options,
        )
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )
    rows = []
    treated = np.asarray(fold_rules(result.nuisance), dtype=float)
    treated = treated if treated.shape[0] == N else treated.T
    w1 = treated.mean(axis=1)
    w0 = 1.0 - w1
    # A row's curve reads the rule of its own fold, the only one that did not see its outcome.
    own, fold = np.full(N, np.nan), np.zeros(N, dtype=int)
    for v, (_, test) in enumerate(result.nuisance.folds):
        own[test], fold[test] = treated[test, v], v
    assert np.isfinite(own).all()
    for name in TARGETS:
        psi, s2, nu2 = TRUTH[name]
        lost = np.mean(w0 * (risk(1, eta) - risk(0, eta)))
        psi -= lost
        full = np.mean(1 / g)
        norms = np.array([nu2 * np.mean(d / g + (1 - d) / (1 - g)) / full for d in treated.T])
        nu, own_norm = np.sqrt(norms).mean(), norms[fold]
        weight = np.where(a == 1, own, 1 - own)
        inverse = weight / np.where(a == 1, g, 1 - g)
        phi = inverse * (y - q) + (1 - own) * risk(0, eta) + own * risk(1, eta) - psi
        moment = 2 * ((1 - own) / (1 - g) + own / g) - inverse**2
        scale = np.sqrt(s2) * nu
        phi_b = nu * ((y - q) ** 2 - s2) / (2 * np.sqrt(s2))
        phi_b = phi_b + np.sqrt(s2) * (moment - own_norm) / (2 * np.sqrt(own_norm))
        rows.append(
            {
                "estimand": name,
                "strength": 0.0,
                "end": "point",
                "drift": result[name].psi - psi - phi.mean(),
                "sd": phi.std() / np.sqrt(N),
            }
        )
        for cf_y, cf_d in STRENGTHS:
            s = np.sqrt(cf_y * cf_d / (1 - cf_d))
            for level in (0.95, 0.975):
                try:
                    b = ov.omitted_variable_bounds(result, name, cf_y=cf_y, cf_d=cf_d, level=level)
                except CapabilityError:  # a negative nu^2
                    rows.append(
                        {
                            "estimand": name,
                            "strength": round(s, 4),
                            "end": "refused",
                            "level": level,
                        }
                    )
                    continue
                try:
                    limits = b.ci_lower, b.ci_upper
                    read = ov.sensitivity_elements(result, name).max_bias_limit
                except CapabilityError:  # a refused limit has no coverage and no scale
                    limits, read = (np.nan, np.nan), np.nan
                for side, end in ((-1, "lower"), (1, "upper")):
                    curve, target = phi + side * s * phi_b, psi + side * s * scale
                    point = result[name].psi + side * s * read
                    limit = limits[0] if side < 0 else limits[1]
                    rows.append(
                        {
                            "estimand": name,
                            "strength": round(s, 4),
                            "end": end,
                            "level": level,
                            "drift": point - target - curve.mean(),
                            "own": result[name].psi - psi - phi.mean(),
                            "sd": curve.std() / np.sqrt(N),
                            "covered": np.nan
                            if np.isnan(limit)
                            else float(side * (limit - target) >= 0),
                            "se_limit": abs(limit - point),
                            "licensed": getattr(b.limit_reading, "licensed", None),
                            "status": result[name].support.label,
                        }
                    )
    return [
        {
            "fit": FIT,
            "pairs": PAIRS,
            "overlap": OVERLAP,
            "signal": SIGNAL,
            "n": N,
            "p": P,
            "seed": seed,
        }
        | r
        for r in rows
    ]


if __name__ == "__main__":
    start, seed, rows = time.time(), int(os.environ.get("FIRST_SEED", "0")), []
    with Pool(JOBS) as pool:
        while time.time() - start < SECONDS:
            for found in pool.imap_unordered(one, range(seed, seed + JOBS)):
                rows += found
            seed += JOBS
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(FIT, OVERLAP, N, P, "draws", seed, "seconds", round(time.time() - start))
