"""Laws, designs and fits of the ``cluster-mass-concentration`` study.

X151-F1 plan section 8: the registered study reruns development study D2's laws, designs and cells
(plans repository, ``rows/X151/fixes/F1/d2/``: ``cells.py``, ``d2.py``, and S1's ``_law.py``) on
its own seed streams. This module ports them unchanged; :mod:`tests.studies.cluster_mass_concentration`
declares the cells, the readings and the gates.

**Point laws.** S1's binary-outcome law on six standard-normal covariates: propensity
:math:`\\mathrm{clip}(\\mathrm{expit}(0.6W_0 - 0.5W_2 + 0.3W_4), 0.08, 0.92)`, outcome
:math:`\\mathrm{expit}(-0.4 + 0.7a + 0.8W_0 - 0.5W_1 + 0.4aW_3 + \\text{offset})`. The offset is the
cluster term of each law:

- ``iid``: none. ``re``: a random intercept, SD :data:`TAU`.
- ``re+``: an intercept :math:`b_0 \\sim N(0, \\tau_0^2)` and a treatment slope
  :math:`b_1 = \\lambda b_0 + N(0, \\tau_1^2)` (:data:`RE_PLUS`).
- ``ct`` and ``ct+``: treatment per cluster, :math:`A_g \\sim \\mathrm{Bernoulli}(\\mathrm{expit}(0.8V_g))`,
  offset :math:`0.5V_g + b_g` with :math:`b_g` of SD :data:`TAU` (``ct+``: :data:`CT_PLUS`);
  ``ctk<k>``: exactly ``k`` treated clusters, ``ct``'s outcome law.
- ``cv``: row-level treatment, the propensity logit plus :math:`V_g`, the outcome offset
  :math:`0.5V_g`. ``cvp``: the propensity logit plus :math:`o_g \\sim N(0, 1)`.
- ``mix6`` and ``mix30``: 6 or 30 of 100 clusters at propensity 0.9, the rest 0.02.
- ``attc``: propensity 0.8 in the largest cluster, 0.1 elsewhere.

**LTMLE laws.** The end-of-study law of ``few-cluster-floor-cross-fitted-ltmle``
(:mod:`tests.studies.clustered_longitudinal_laws`) at the cell's sizes: ``iid`` without a latent,
``re`` with the floor study's scaled latent, ``re+`` with a logit-scale offset
:math:`b_0 + b_1 A_1` on the last outcome (:data:`LTMLE_RE_PLUS`), whose regimen means
:func:`ltmle_offset_truths` integrates.

**Truths.** :func:`point_truth` draws 2,000,000 rows on seed :data:`TRUTH_SEED` with the cluster
terms drawn per row; ``cluster_mass_concentration_inputs.json`` records D2's values, which the
``truths`` command recomputes.
"""

from __future__ import annotations

import warnings
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit

#: Rows per point draw.
N: Final[int] = 2000
#: S1's ``re`` random-intercept SD (logit scale).
TAU: Final[float] = 0.8
#: ``re+``: intercept SD, slope SD and the slope's loading on the intercept.
RE_PLUS: Final[dict[str, float]] = {"tau0": 1.8, "tau1": 3.0, "lam": -2.0}
#: LTMLE ``re+``: the same terms on the last outcome's logit.
LTMLE_RE_PLUS: Final[dict[str, float]] = {"tau0": 5.0, "tau1": 6.0, "lam": -3.0}
CT_ALPHA: Final[float] = 0.8
CT_BETA: Final[float] = 0.5
CT_PLUS: Final[dict[str, float]] = {"tau0": 1.5}
CV_GAMMA: Final[float] = 1.0
CVP_SD: Final[float] = 1.0
#: (treated-at-high clusters, high propensity, low propensity).
MIX: Final[tuple[int, float, float]] = (6, 0.9, 0.02)
MIX30: Final[tuple[int, float, float]] = (30, 0.9, 0.02)
#: (propensity in the largest cluster, elsewhere).
ATT_CONC: Final[tuple[float, float]] = (0.8, 0.1)
#: The truth draws' seed (D2's).
TRUTH_SEED: Final[int] = 20261207
#: S1's covariate names.
COV: Final[tuple[str, ...]] = tuple(f"w{j}" for j in range(6))


def g_true(W: np.ndarray) -> np.ndarray:
    """S1's propensity."""
    return np.clip(expit(0.6 * W[:, 0] - 0.5 * W[:, 2] + 0.3 * W[:, 4]), 0.08, 0.92)


def q_bin(a: Any, W: np.ndarray) -> np.ndarray:
    """S1's outcome probability."""
    return expit(-0.4 + 0.7 * a + 0.8 * W[:, 0] - 0.5 * W[:, 1] + 0.4 * a * W[:, 3])


def _lin(W: np.ndarray) -> np.ndarray:
    return 0.6 * W[:, 0] - 0.5 * W[:, 2] + 0.3 * W[:, 4]


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(p, 0.08, 0.92)


def _lq(a: Any, W: np.ndarray) -> np.ndarray:
    p = q_bin(a, W)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------------- designs
def _giant(share: float) -> np.ndarray:
    k = round(N * share)
    return np.r_[k, np.ones(N - k, int)]


def _renorm(m: np.ndarray) -> np.ndarray:
    return np.maximum(1, np.round(m / m.sum() * N)).astype(int)


def sizes(design: str, rng: np.random.Generator) -> np.ndarray:
    """Cluster sizes of one replicate; the random designs draw from ``rng``."""
    if design.startswith("giant"):
        return _giant(float(design[5:]))
    if design == "fewlarge":  # 4 clusters of 15%, 96 sharing 40%
        big = np.full(4, int(0.15 * N))
        rest = N - big.sum()
        small = np.full(96, rest // 96)
        small[: rest - small.sum()] += 1
        return np.r_[big, small]
    if design == "tenlarge":  # 10 clusters of 5%, 100 of 10 rows
        return np.r_[np.full(10, N // 20), np.full(100, N // 200)]
    if design.startswith("equal") and "x" in design:  # equal12x15: 12 clusters of 15 rows
        J_text, m_text = design[5:].split("x")
        return np.full(int(J_text), int(m_text))
    if design == "equal201":  # 201 x 10 rows: exactly equal
        return np.full(201, 10)
    if design.startswith("equal"):
        J = int(design[5:])
        base = np.full(J, N // J)
        base[: N - base.sum()] += 1
        return base
    if design == "slack10":  # K0 = 8.67
        return np.r_[250, np.full(9, 100)]
    if design == "floor9":
        return np.full(9, 10)
    if design == "floor10":
        return np.full(10, 10)
    if design == "ltmle5":  # K0 = 4.5, I = 1.016
        return np.array([600, 400, 400, 400, 200])
    if design == "psu_giant0.5":  # one PSU of 1,000 and 40 of 25
        return np.r_[1000, np.full(40, 25)]
    if design.startswith("geom_J"):
        J = int(design[6:])
        return _renorm(rng.geometric(J / N, J).astype(float))
    if design.startswith("lnorm"):
        sig, J_text = design[5:].split("_J")
        return _renorm(np.exp(rng.normal(0, float(sig), int(J_text))))
    if design.startswith("pois20_J"):
        J = int(design[8:])
        return _renorm(np.maximum(1, rng.poisson(20, J)).astype(float))
    if design == "unif2_18_J10":  # few-cluster-point-estimands' size law, not renormalised
        return rng.integers(2, 19, 10)
    raise ValueError(design)


# -------------------------------------------------------------------------------- point laws
def point_draw(
    cell: dict[str, Any], rng: np.random.Generator
) -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray]:
    """One replicate of a point cell: (frame, covariates, cluster codes, weights)."""
    law = cell["law"]
    sz = sizes(cell["design"], rng)
    J = sz.size
    n = int(sz.sum())
    cl = np.repeat(np.arange(J), sz)
    W = rng.normal(size=(n, 6))
    off = np.zeros(n)
    v = None
    if law in ("iid", "jk1_iid"):
        A = rng.binomial(1, g_true(W))
    elif law == "re":
        A = rng.binomial(1, g_true(W))
        off = rng.normal(scale=TAU, size=J)[cl]
    elif law == "re+":
        A = rng.binomial(1, g_true(W))
        b0 = rng.normal(scale=RE_PLUS["tau0"], size=J)
        b1 = RE_PLUS["lam"] * b0 + rng.normal(scale=RE_PLUS["tau1"], size=J)
        off = b0[cl] + b1[cl] * A
    elif law in ("ct", "ct+") or law.startswith("ctk"):
        V = rng.normal(size=J)
        if law.startswith("ctk"):
            Ag = np.zeros(J, int)
            Ag[rng.permutation(J)[: int(law[3:])]] = 1
        else:
            Ag = rng.binomial(1, expit(CT_ALPHA * V))
        tau = CT_PLUS["tau0"] if law == "ct+" else TAU
        A = Ag[cl]
        off = CT_BETA * V[cl] + rng.normal(scale=tau, size=J)[cl]
        v = V[cl]
    elif law == "cv":
        V = rng.normal(size=J)
        A = rng.binomial(1, _clip(expit(_lin(W) + CV_GAMMA * V[cl])))
        off = CT_BETA * V[cl]
        v = V[cl]
    elif law == "cvp":
        o = rng.normal(scale=CVP_SD, size=J)
        A = rng.binomial(1, _clip(expit(_lin(W) + o[cl])))
        v = o[cl]
    elif law in ("mix6", "mix30"):
        k, hi, lo = MIX if law == "mix6" else MIX30
        h = np.zeros(J, bool)
        h[rng.permutation(J)[:k]] = True
        A = rng.binomial(1, np.where(h[cl], hi, lo))
        v = h[cl].astype(float)
    elif law == "attc":
        hi, lo = ATT_CONC
        big = cl == int(np.argmax(sz))
        A = rng.binomial(1, np.where(big, hi, lo))
        v = big.astype(float)
    else:
        raise ValueError(law)
    Y = rng.binomial(1, expit(_lq(A, W) + off)).astype(float)
    d = pd.DataFrame(W, columns=list(COV))
    cov = list(COV)
    if v is not None:
        d["v"] = v
        cov.append("v")
    d["A"] = A
    d["Y"] = Y
    d["cl"] = cl
    wt = cell.get("weights")
    w = np.ones(n) if wt is None else np.where(cl == 0, 10.0, 1.0) if wt == "w10" else 1.0 / sz[cl]
    d["w"] = w
    return d, cov, cl, w


def point_truth(law: str, n: int = 2_000_000, seed: int = TRUTH_SEED) -> dict[str, float]:
    """ATE, EY1, EY0 and ATT, with the cluster terms drawn per row (sizes are not informative)."""
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(n, 6))
    off1 = off0 = np.zeros(n)
    g = g_true(W)
    if law == "re":
        b = rng.normal(scale=TAU, size=n)
        off1 = off0 = b
    elif law == "re+":
        b0 = rng.normal(scale=RE_PLUS["tau0"], size=n)
        b1 = RE_PLUS["lam"] * b0 + rng.normal(scale=RE_PLUS["tau1"], size=n)
        off0 = b0
        off1 = b0 + b1
    elif law in ("ct", "ct+") or law.startswith("ctk"):
        V = rng.normal(size=n)
        tau = CT_PLUS["tau0"] if law == "ct+" else TAU
        off1 = off0 = CT_BETA * V + rng.normal(scale=tau, size=n)
        g = np.full(n, 0.5) if law.startswith("ctk") else expit(CT_ALPHA * V)
    elif law == "cv":
        V = rng.normal(size=n)
        off1 = off0 = CT_BETA * V
        g = _clip(expit(_lin(W) + CV_GAMMA * V))
    elif law == "cvp":
        g = _clip(expit(_lin(W) + rng.normal(scale=CVP_SD, size=n)))
    elif law in ("mix6", "mix30", "attc"):
        # the propensity reads cluster membership only, independent of (W, Y^a): ATT = ATE
        g = np.ones(n)
    p1 = expit(_lq(1, W) + off1)
    p0 = expit(_lq(0, W) + off0)
    return {
        "ate": float(np.mean(p1 - p0)),
        "ey1": float(p1.mean()),
        "ey0": float(p0.mean()),
        "att": float(np.sum(g * (p1 - p0)) / g.sum()),
    }


def learners() -> tuple[Any, Any]:
    """S1's learners: a pairwise-interaction logistic outcome model, a logistic propensity."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    q = make_pipeline(
        PolynomialFeatures(2, interaction_only=True, include_bias=False),
        LogisticRegression(max_iter=2000),
    )
    return q, LogisticRegression(max_iter=2000)


def fit_point(cell: dict[str, Any], d: pd.DataFrame, cov: list[str], fold_seed: int) -> Any:
    """Stacked TMLE of the cell's estimands; JK1 cells through a replicate design, PSU = cluster.

    ``fold_seed`` is the estimator's ``random_state`` (its fold assignment), which the study
    derives from the replicate's own seed sequence.
    """
    from cleverly.estimators import TMLE

    q, g = learners()
    estimator = TMLE(
        outcome_learner=q,
        treatment_learner=g,
        random_state=fold_seed,
        estimands=tuple(cell["estimands"]),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cell["kind"] == "jk1":
            from cleverly import ReplicateDesign
            from cleverly.data import CausalData

            J = int(d["cl"].max()) + 1
            cl = d["cl"].to_numpy()
            cols = {
                f"r{j}": np.where(cl == j, 0.0, J / (J - 1)) * d["w"].to_numpy() for j in range(J)
            }
            frame = pd.concat([d, pd.DataFrame(cols, index=d.index)], axis=1)
            data = CausalData.from_frame(
                frame,
                outcome="Y",
                treatment="A",
                covariates=cov,
                weights="w",
                id="cl",
                replicates=ReplicateDesign(columns=tuple(cols), type="JK1"),
            )
            return estimator.fit(data).single()
        kw = {"weights": "w"} if cell.get("weights") else {}
        return estimator.fit(d, outcome="Y", treatment="A", covariates=cov, id="cl", **kw).single()


# ------------------------------------------------------------------------------------- LTMLE
def ltmle_draw(
    cell: dict[str, Any], rng: np.random.Generator, seed: int
) -> tuple[pd.DataFrame, dict[str, float], np.ndarray]:
    """The floor study's end-of-study law at the cell's sizes: (frame, truths, cluster codes)."""
    from cleverly.datasets import make_longitudinal
    from cleverly.datasets.longitudinal import _outcome_probability
    from tests.studies import clustered_longitudinal_laws as law

    sz = sizes(cell["design"], rng)
    J = sz.size
    n = int(sz.sum())
    ids = np.repeat(np.arange(J), sz)
    kind = cell["law"].removeprefix("ltmle_")
    latent, delta = {"iid": ("scaled", 0.0), "re": ("scaled", law.DELTA), "re+": ("scaled", 0.0)}[
        kind
    ]
    frame, truth = make_longitudinal(n=n, seed=seed, censoring=True, backend="pandas")
    a1 = frame["A1"].to_numpy().astype(int)
    p = _outcome_probability(
        frame["W1"].to_numpy(),
        frame["W2"].to_numpy(),
        np.nan_to_num(frame["L2"].to_numpy()),
        frame["A1"].to_numpy(),
        np.nan_to_num(frame["A2"].to_numpy()),
    )
    truths = {key: float(value) for key, value in truth.items()}
    if kind == "re+":
        b0 = rng.normal(scale=LTMLE_RE_PLUS["tau0"], size=J)
        b1 = LTMLE_RE_PLUS["lam"] * b0 + rng.normal(scale=LTMLE_RE_PLUS["tau1"], size=J)
        p = expit(np.log(p / (1 - p)) + b0[ids] + b1[ids] * a1)
        truths = ltmle_offset_truths()
    u = law.cluster_latents(latent, J, seed)[ids, a1]
    y = (
        law.child_stream(seed, law.OUTCOME_STREAM).random(n)
        < law.perturbed_probability(p, u, delta)
    ).astype(float)
    frame["Y"] = np.where(frame["Y"].notna().to_numpy(), y, np.nan)
    frame["id"] = ids.astype(float)
    return frame, truths, ids


_LT_TRUTH: dict[str, float] = {}


def ltmle_offset_truths(nodes: int = 48, zpts: int = 1601) -> dict[str, float]:
    """Regimen means of the LTMLE ``re+`` law.

    make_longitudinal's Gauss-Hermite rule over ``W1``, ``W2`` and ``L2``'s noise, and a trapezoid
    rule on ``zpts`` points over [-8, 8] SDs for the regimen's logit offset (SD ``tau0`` under
    ``never``, :math:`\\sqrt{(1 + \\lambda)^2\\tau_0^2 + \\tau_1^2}` under ``always``).
    """
    if not _LT_TRUTH:
        from cleverly.datasets.longitudinal import _L2, _outcome_probability

        P = LTMLE_RE_PLUS
        pts, wts = np.polynomial.hermite_e.hermegauss(nodes)
        wts = wts / np.sqrt(2.0 * np.pi)
        w1 = pts.reshape(-1, 1, 1)
        w2 = pts.reshape(1, -1, 1)
        noise = pts.reshape(1, 1, -1)
        mass = (wts.reshape(-1, 1, 1) * wts.reshape(1, -1, 1) * wts.reshape(1, 1, -1)).ravel()
        z = np.linspace(-8, 8, zpts)
        wz = np.exp(-z * z / 2)
        wz[[0, -1]] /= 2
        wz /= wz.sum()
        out = {}
        for lab, a, sd in (
            ("never", 0.0, P["tau0"]),
            ("always", 1.0, float(np.hypot((1 + P["lam"]) * P["tau0"], P["tau1"]))),
        ):
            pr = _outcome_probability(w1, w2, _L2["w1"] * w1 + _L2["a1"] * a + noise, a, a).ravel()
            lg = np.log(pr / (1 - pr))
            out[f"ey_regimen[{lab}]"] = float(
                sum(wk * np.sum(mass * expit(lg + sd * zk)) for zk, wk in zip(z, wz, strict=True))
            )
        out["ate_regimen[always vs never]"] = out["ey_regimen[always]"] - out["ey_regimen[never]"]
        _LT_TRUTH.update(out)
    return dict(_LT_TRUTH)


def fit_ltmle(frame: pd.DataFrame, J: int) -> Any:
    """The floor study's cross-fitted LTMLE (few_cluster_floor_ltmle's subject), two regimens."""
    from cleverly.longitudinal import LTMLE
    from tests.studies import few_cluster_floor_ltmle as fl

    settings: dict[str, Any] = {
        "reference": fl.REFERENCE,
        "outcome_learner": fl.floor.ParametricQuasiBinomialGLM(numerical_separation=True),
        "pseudo_learner": fl.floor.ParametricQuasiBinomialGLM(numerical_separation=True),
        "treatment_learner": fl.floor.ParametricKnownMechanism("treatment"),
        "censoring_learner": fl.floor.ParametricKnownMechanism("censoring"),
        "n_folds": fl.folds(J),
        "learner_folds": fl.LEARNER_FOLDS,
        "g_bounds": fl.G_BOUNDS,
        "simultaneous": False,
        "max_iter": 100,
        "tol": 1e-10,
        "random_state": fl.RANDOM_STATE,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LTMLE({"never": 0, "always": 1}, **settings).fit(
            frame, outcome="Y", id="id", **fl.NODES
        )
