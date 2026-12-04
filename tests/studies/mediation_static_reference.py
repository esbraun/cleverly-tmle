r"""The ``medoutcon`` comparator of ``mediation-static``: inputs, matched learners, NumPy mirror.

The comparator run (X135; plan X5 5.5) hands R ``medoutcon`` at the pinned commit each primary
replicate of ``S`` and ``S0`` as drawn, and fits it with learners matched to the subject's truth
cell (:func:`tests.studies._mediation_static_law.learners`):

- ``g`` (``A ~ W``), ``q`` (``Z ~ A + W``) and ``b`` (``Y ~ M + Z + A + W + A:M2``) are the same
  unpenalized logistic GLMs;
- ``h`` (``A ~ M + W``) and ``r`` (``Z ~ A + M + W``) are logistic regressions on the law's true
  logit, the subject's :class:`~tests.studies._mediation_static_law.TrueLogit`;
- ``u`` and ``v`` are least squares, per cell of the design, on 1 and the law's true conditional
  mean of ``medoutcon``'s own pseudo-outcome: :func:`u_feature` (the Lemma-1 ``u``, at
  ``A = a'`` and ``Z = z``) and :func:`v_feature`.  The subject's ``u`` targets another function
  (plan 5.5), so a class matched to the subject's would be misspecified here.

Every class is correctly specified, so both estimators are consistent and efficient on the same
draws; they differ by design in the cross-fitting (``medoutcon`` draws its own ten folds per
contrast), the targeting submodel and the variance (``medoutcon``'s initial EIF).  The paired
rows are therefore read under the record's :class:`~tests.studies.evidence.registry.Margins`
(paired mean difference, RMSE, and the reference's own bias and coverage), not an exact gate.

:func:`mirror` restates ``medoutcon``'s ``est_tml`` (``R/estimators.R``, ``cv_eif`` and
``est_tml``; ``R/fit_mechanisms.R``) in NumPy with these learners, on its own random folds.  It
is the cloud's prediction of the R run's margins; it reads only the columns R reads.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from tests.studies import _mediation_static_law as law

#: The comparator's mutation environment variable and declared mutations (input side).
MUTATION_ENV = "CLEVERLY_X5_MUTATION"
MUTATIONS = {"none": 0, "flipped_treatment": 1, "permuted_mediators": 2, "natural_order": 3}
#: The smoke's fold export: ``1`` makes the runner write each contrast's folds beside its rows
#: (``fold_ids``), so :func:`fold_parity` can refit the mirror on ``medoutcon``'s own folds.
FOLDS_ENV = "CLEVERLY_X135_EXPORT_FOLDS"
ENVIRONMENT = {MUTATION_ENV: "none", FOLDS_ENV: "0"}
#: The contrasts ``(a', a*)`` R fits, one ``medoutcon`` call each, in the record's block order.
CONTRASTS = {"theta11": (1, 1), "theta10": (1, 0), "theta00": (0, 0)}
#: Each effect as the difference of two contrasts (the law's ``EFFECTS``).
EFFECT_BLOCKS = {
    "direct": ("theta10", "theta00"),
    "indirect": ("theta11", "theta10"),
    "total": ("theta11", "theta00"),
}
#: ``medoutcon``'s numerical bound (``bound_precision``) and its tilt guard.
PRECISION = 1e-5
TILT_TOL = 2.0
MAX_ITER = 10
#: The Gauss-Hermite nodes of every feature, the subject's.
KM = 20


def mutation() -> str:
    """The declared mutation named by :data:`MUTATION_ENV`, ``"none"`` by default."""
    name = os.environ.get(MUTATION_ENV, "none")
    if name not in MUTATIONS:
        raise ValueError(f"{MUTATION_ENV}={name!r} is not a declared mutation")
    return name


def columns(frame: pd.DataFrame, name: str, seed: int) -> pd.DataFrame:
    """The archive columns of one replicate: the data R reads, after the declared mutation.

    **Row order.**  With ``Z`` observed the rows are handed sorted by ``Z`` (stable), the rows
    with ``Z = 0`` first.  ``medoutcon``'s ``fit_nuisance_v`` (``R/fit_mechanisms.R``) loops over
    ``unique(train_data$Z)`` and labels its first result ``Z = 0`` and its second ``Z = 1``; a
    fold whose first training row has ``Z = 1`` swaps ``b(a', 1, .)`` and ``b(a', 0, .)`` in the
    targeting and the substitution (:func:`label_swap`).  ``origami`` training sets are in row
    order, so with the ``Z = 0`` rows first no fold triggers it.  ``natural_order`` hands the
    rows as drawn: the control that the swap is real and that the sort removes it.

    ``flipped_treatment`` hands R ``1 - A``, so every contrast reads its mirror image (every
    effect moves by several of its SDs).  ``permuted_mediators`` permutes the rows of ``(M1,
    M2)`` with ``seed``, which cuts the path through the mediators: the indirect effect
    (``iie``, ``nie``) moves to about zero, from 0.11 on both laws.
    """
    keep = ["W1", "W2", "W3", "A", *(["Z"] if "Z" in frame else []), "M1", "M2", "Y"]
    out = frame.loc[:, keep].astype(float).reset_index(drop=True)
    if "Z" in out and name != "natural_order":
        out = out.sort_values("Z", kind="stable", ignore_index=True)
    if name == "flipped_treatment":
        out["A"] = 1.0 - out["A"]
    elif name == "permuted_mediators":
        order = np.random.default_rng(seed).permutation(len(out))
        out[["M1", "M2"]] = out.loc[order, ["M1", "M2"]].to_numpy()
    out["design__mutation"] = float(MUTATIONS[name])
    return out


# ------------------------------------------------------------------ the law's features


def _clip(p: np.ndarray, bound: float) -> np.ndarray:
    """``medoutcon``'s ``bound_precision`` then ``bound_propensity`` at ``(bound, 1 - bound)``."""
    return np.clip(np.clip(p, PRECISION, 1.0 - PRECISION), bound, 1.0 - bound)


def _level(p: Any, value: float) -> Any:
    return p if value == 1.0 else 1.0 - p


def u_feature(
    model: law.Law, w: np.ndarray, treated: int, control: int, z: int, bound: float
) -> np.ndarray:
    r"""``E[b(a', z, M, W) c(z, M, W) | A = a', Z = z, W]``, ``medoutcon``'s ``u`` target.

    :math:`c = g(a')\, q(z \mid a')\, h(a^*) / \{g(a^*)\, r(z \mid a', M)\, h(a')\}` with ``g``
    and ``h`` bounded as ``medoutcon`` bounds them; without ``Z`` the ``q / r`` factor is 1 and
    ``M`` is drawn at ``z = 0``.  Exact over ``M1``, Gauss-Hermite over ``M2``.
    """
    w1, w2, w3 = w[:, 0], w[:, 1], w[:, 2]
    a = float(treated)
    zz = float(z) if model.has_z else 0.0
    g = model.g1(w1, w2, w3)
    ratio_g = _clip(_level(g, a), bound) / _clip(_level(g, float(control)), bound)
    q = _level(model.q1(a, w1, w3), zz) if model.has_z else 1.0
    nodes, weights = law._gauss_hermite(KM)
    out = np.zeros(len(w))
    for m1 in (0.0, 1.0):
        pm = _level(model.m1_one(a, zz, w2), m1)
        for node, weight in zip(nodes, weights, strict=True):
            m2 = model.m2_mean(a, zz, m1, w1) + node
            h = model.h1(m1, m2, w1, w2, w3)
            ratio_h = _clip(_level(h, float(control)), bound) / _clip(_level(h, a), bound)
            ratio_z = q / _level(model.r1(a, m1, m2, w1, w2, w3), zz) if model.has_z else 1.0
            out += pm * weight * model.b(a, zz, m1, m2, w1, w2, w3) * ratio_g * ratio_z * ratio_h
    return out


def v_feature(model: law.Law, a: np.ndarray, w: np.ndarray, treated: int) -> np.ndarray:
    r"""``E[\sum_z q(z | a', W) b(a', z, M, W) | A = a, W]``, ``medoutcon``'s ``v`` target."""
    design = np.column_stack([a, w])
    features = law.true_pseudo_features(model, design, KM)
    # Columns (u1, v1, u0, v0) with Z, (v1, v0) without.
    if model.has_z:
        return features[:, 1 if treated == 1 else 3]
    return features[:, 0 if treated == 1 else 1]


def h_logit(model: law.Law, m: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The true logit of ``h = P(A = 1 | M, W)``."""
    p = model.h1(m[:, 0], m[:, 1], w[:, 0], w[:, 1], w[:, 2])
    return logit(np.clip(p, 1e-12, 1.0 - 1e-12))


def r_logit(model: law.Law, a: np.ndarray, m: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The true logit of ``r = P(Z = 1 | A, M, W)``."""
    p = model.r1(a, m[:, 0], m[:, 1], w[:, 0], w[:, 1], w[:, 2])
    return logit(np.clip(p, 1e-12, 1.0 - 1e-12))


# ------------------------------------------------------------------ learners


def _logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unpenalized logistic MLE with an intercept, by Newton's method to machine precision."""
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(design.shape[1])
    for _ in range(100):
        mean = expit(design @ beta)
        hessian = (design * (mean * (1.0 - mean))[:, None]).T @ design
        step = np.linalg.lstsq(hessian, design.T @ (y - mean), rcond=None)[0]
        beta = beta + step
        if np.max(np.abs(step)) < 1e-12 * (1.0 + np.max(np.abs(beta))):
            break
    return beta


def _predict(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
    return expit(beta[0] + x @ beta[1:])


def _least_squares(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(x)), x])
    return np.linalg.lstsq(design, y, rcond=None)[0]


# ------------------------------------------------------------------ the mirror


def _b_design(a: np.ndarray, z: np.ndarray | None, m: np.ndarray, w: np.ndarray) -> np.ndarray:
    parts = [a[:, None], *([z[:, None]] if z is not None else []), m, w, (a * m[:, 1])[:, None]]
    return np.column_stack(parts)


def label_swap(z_train: np.ndarray) -> bool:
    """Whether ``medoutcon``'s ``fit_nuisance_v`` swaps its ``Z = 0`` and ``Z = 1`` outcome curves.

    Its loop runs over ``unique(train_data$Z)``, in order of first appearance, and reads the
    first result as ``Z = 0``: the curves swap when the first training row has ``Z = 1`` (and
    both levels occur).  The pseudo-outcome is a sum over both and does not move.
    """
    return len(np.unique(z_train)) > 1 and z_train[0] == 1.0


def _cv_eif(
    model: law.Law,
    data: dict[str, np.ndarray],
    train: np.ndarray,
    valid: np.ndarray,
    contrast: tuple[int, int],
    bound: float,
) -> dict[str, np.ndarray]:
    """``cv_eif`` on one fold: the nuisances fitted on ``train`` and the EIF on ``valid``."""
    treated, control = contrast
    has_z = model.has_z
    w, m, a, y = data["W"], data["M"], data["A"], data["Y"]
    z = data["Z"] if has_z else np.ones(len(a))
    t, v = train, valid
    n_v = len(v)
    ones_t, ones_v = np.ones(len(t)), np.ones(n_v)

    # g and h, bounded.
    g_fit = _logistic(w[t], a[t])
    h_feat = h_logit(model, m, w)
    h_fit = _logistic(h_feat[t][:, None], a[t])

    def treat(p: np.ndarray, level: int) -> np.ndarray:
        return _clip(_level(p, float(level)), bound)

    g_t, g_v = _predict(g_fit, w[t]), _predict(g_fit, w[v])
    h_t, h_v = _predict(h_fit, h_feat[t][:, None]), _predict(h_fit, h_feat[v][:, None])
    g_prime_t, g_star_t = treat(g_t, treated), treat(g_t, control)
    g_prime, g_star = treat(g_v, treated), treat(g_v, control)
    h_prime_t, h_star_t = treat(h_t, treated), treat(h_t, control)
    h_prime, h_star = treat(h_v, treated), treat(h_v, control)

    # b.
    zb = z if has_z else None
    b_fit = _logistic(_b_design(a[t], zb[t] if zb is not None else None, m[t], w[t]), y[t])

    def b_at(rows: np.ndarray, a_value: float, z_value: Any) -> np.ndarray:
        aa = np.full(len(rows), a_value)
        if has_z:
            zz = z[rows] if z_value is None else np.full(len(rows), z_value)
            return _predict(b_fit, _b_design(aa, zz, m[rows], w[rows]))
        return _predict(b_fit, _b_design(aa, None, m[rows], w[rows]))

    b_prime_t, b_prime = b_at(t, treated, None), b_at(v, treated, None)

    # q and r (unbounded); natural: 1.
    if has_z:
        q_fit = _logistic(np.column_stack([a[t], w[t]]), z[t])
        r_feat_prime = r_logit(model, np.full(len(a), float(treated)), m, w)
        r_feat_obs = r_logit(model, a, m, w)
        r_fit = _logistic(r_feat_obs[t][:, None], z[t])

        def q_one(rows: np.ndarray) -> np.ndarray:
            return _predict(q_fit, np.column_stack([np.full(len(rows), treated), w[rows]]))

        def r_one(rows: np.ndarray) -> np.ndarray:
            return _predict(r_fit, r_feat_prime[rows][:, None])

        q_one_t, q_one_v = q_one(t), q_one(v)
        r_one_t, r_one_v = r_one(t), r_one(v)
        q_nat_t = np.where(z[t] == 1, q_one_t, 1 - q_one_t)
        q_nat_v = np.where(z[v] == 1, q_one_v, 1 - q_one_v)
        r_nat_t = np.where(z[t] == 1, r_one_t, 1 - r_one_t)
        r_nat_v = np.where(z[v] == 1, r_one_v, 1 - r_one_v)
    else:
        q_one_t = q_nat_t = r_nat_t = ones_t
        q_one_v = q_nat_v = r_one_v = r_nat_v = ones_v

    # u: pseudo-outcome on the training rows, per (A, Z) cell on 1 and the true feature.
    c_t = (g_prime_t / g_star_t) * (q_nat_t / r_nat_t) * (h_star_t / h_prime_t)
    u_pseudo = b_prime_t * c_t
    levels = (0, 1) if has_z else (1,)
    feats = {lv: u_feature(model, w, treated, control, lv, bound) for lv in levels}
    u_coef = {}
    for arm in (0, 1):
        for lv in levels:
            rows = (a[t] == arm) & (z[t] == lv)
            u_coef[(arm, lv)] = _least_squares(feats[lv][t][rows][:, None], u_pseudo[rows])

    def u_pred(z_value: int) -> np.ndarray:
        lv = z_value if has_z else 1
        coef = u_coef[(treated, lv)]
        return coef[0] + coef[1] * feats[lv][v]

    u_int = np.round(u_pred(1) - u_pred(0), 10) if has_z else np.zeros(n_v)

    # v: pseudo-outcome on the training rows, per arm on 1 and the true feature.
    if has_z:
        b1_t, b0_t = b_at(t, treated, 1.0), b_at(t, treated, 0.0)
        b1_v, b0_v = b_at(v, treated, 1.0), b_at(v, treated, 0.0)
        v_pseudo_t = b1_t * q_one_t + b0_t * (1 - q_one_t)
        v_pseudo_v = b1_v * q_one_v + b0_v * (1 - q_one_v)
        if label_swap(z[t]):
            b1_v, b0_v = b0_v, b1_v
    else:
        b1_t, b1_v = b_at(t, treated, 0.0), b_at(v, treated, 0.0)
        b0_v = np.zeros(n_v)
        v_pseudo_t, v_pseudo_v = b1_t, b1_v
    v_feat_t = v_feature(model, a[t], w[t], treated)
    v_feat_star = v_feature(model, np.full(n_v, float(control)), w[v], treated)
    v_coef = {}
    for arm in (0, 1):
        rows = a[t] == arm
        v_coef[arm] = _least_squares(v_feat_t[rows][:, None], v_pseudo_t[rows])
    v_star = v_coef[control][0] + v_coef[control][1] * v_feat_star

    ipw_prime = (a[v] == treated) / g_prime
    ipw_star = (a[v] == control) / g_star
    c_star = (g_prime / g_star) * (q_nat_v / r_nat_v) * (h_star / h_prime)
    eif_y = ipw_prime * c_star / np.mean(ipw_prime * c_star) * (y[v] - b_prime)
    eif_u = ipw_prime / np.mean(ipw_prime) * u_int * (z[v] - q_one_v)
    eif_v = ipw_star / np.mean(ipw_star) * (v_pseudo_v - v_star)
    return {
        "g_prime": g_prime,
        "g_star": g_star,
        "h_prime": h_prime,
        "h_star": h_star,
        "q_nat": q_nat_v,
        "q_one": q_one_v,
        "r_nat": r_nat_v,
        "r_one": r_one_v,
        "v_star": v_star,
        "u_int": u_int,
        "b_prime": b_prime,
        "b_one": b1_v,
        "b_zero": b0_v,
        "D": eif_y + eif_u + eif_v + v_star,
    }


def _bounded_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, PRECISION, 1.0 - PRECISION))


def _tilt(y: np.ndarray, offset: np.ndarray, covariate: np.ndarray, weights: np.ndarray) -> float:
    """``glm2(y ~ -1 + offset + covariate, binomial, weights)``'s coefficient, by Newton."""
    eps = 0.0
    for _ in range(100):
        mean = expit(offset + eps * covariate)
        score = np.sum(weights * covariate * (y - mean))
        info = np.sum(weights * covariate**2 * mean * (1.0 - mean))
        if info <= 0 or not np.isfinite(info):
            return float("nan")
        step = score / info
        eps += step
        if abs(step) < 1e-10 * (1.0 + abs(eps)):
            return eps
    return float("nan")


def _intercept_tilt(y: np.ndarray, offset: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``glm2(y ~ offset(offset), binomial, weights)``: the fitted means."""
    return expit(offset + _tilt(y, offset, np.ones(len(y)), weights))


def contrast_fit(
    model: law.Law,
    data: dict[str, np.ndarray],
    folds: np.ndarray,
    contrast: tuple[int, int],
    bound: float,
) -> tuple[float, float, np.ndarray]:
    """``est_tml`` of one contrast: ``(theta, var, eif)``, ``eif`` in the data's row order."""
    treated, control = contrast
    n = len(data["Y"])
    parts = []
    order = []
    for fold in np.unique(folds):
        valid = np.flatnonzero(folds == fold)
        train = np.flatnonzero(folds != fold)
        parts.append(_cv_eif(model, data, train, valid, contrast, bound))
        order.append(valid)
    idx = np.concatenate(order)
    est = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    a, y = data["A"][idx], data["Y"][idx]
    z = data["Z"][idx] if model.has_z else np.ones(n)
    ipw_prime = (a == treated) / est["g_prime"]
    c_mult = (est["g_prime"] / est["g_star"]) * (est["h_star"] / est["h_prime"])
    se = np.sqrt(np.var(est["D"], ddof=1) / n)
    stop = se / np.log(n)
    q_one, q_nat, r_one, r_nat = est["q_one"], est["q_nat"], est["r_one"], est["r_nat"]
    b_nat, b_one, b_zero = est["b_prime"], est["b_one"], est["b_zero"]
    b_score = q_score = np.inf
    converged, n_iter = False, 0
    while not converged and n_iter <= MAX_ITER:
        if np.mean(b_score) > stop:
            c_nat = (q_nat / r_nat) * c_mult
            c_one = (q_one / r_one) * c_mult
            c_zero = c_one if not model.has_z else ((1 - q_one) / (1 - r_one)) * c_mult
            weights = (a == treated) / est["g_prime"]
            eps = _tilt(y, _bounded_logit(b_nat), c_nat, weights)
            if not np.isfinite(eps) or abs(eps) > TILT_TOL:
                eps = 0.0
            b_nat = expit(_bounded_logit(b_nat) + eps * c_nat)
            b_one = expit(_bounded_logit(b_one) + eps * c_one)
            b_zero = expit(_bounded_logit(b_zero) + eps * c_zero)
            b_score = ipw_prime * c_nat * (y - b_nat)
        else:
            b_score = 0.0
        if np.mean(q_score) > stop:
            if model.has_z:
                weights = (a == treated) / est["g_prime"]
                eps = _tilt(z, _bounded_logit(q_one), est["u_int"], weights)
                if not np.isfinite(eps) or abs(eps) > TILT_TOL:
                    eps = 0.0
                q_one = expit(_bounded_logit(q_one) + eps * est["u_int"])
                q_nat = z * q_one + (1 - z) * (1 - q_one)
            else:
                q_one = q_nat = z
            q_score = ipw_prime * est["u_int"] * (z - q_one)
        else:
            q_score = 0.0
        converged = bool(np.all(np.abs([np.mean(b_score), np.mean(q_score)]) < stop))
        n_iter += 1
    v_pseudo = np.clip(b_one * q_one + b_zero * (1 - q_one), PRECISION, 1.0 - PRECISION)
    weights = (a == control) / est["g_star"]
    v_tmle = _intercept_tilt(v_pseudo, _bounded_logit(est["v_star"]), weights)
    theta = float(np.mean(v_tmle))
    eif = np.empty(n)
    eif[idx] = est["D"]
    return theta, float(np.var(eif, ddof=1) / n), eif - theta


def mirror(
    frame: pd.DataFrame,
    scenario: str,
    *,
    seed: int,
    bound: float = law.BOUND,
    folds: dict[str, np.ndarray] | None = None,
) -> dict[str, tuple[float, float]]:
    """The NumPy restatement of the R run on one archive frame: ``{estimand: (estimate, se)}``.

    ``medoutcon`` draws its own folds per contrast; the mirror draws them from ``seed``, or
    takes them from ``folds`` (contrast -> fold of each row, :func:`fold_parity`).
    """
    model = law.LAWS[scenario]
    data = {
        "W": frame.loc[:, list(law.COVARIATES)].to_numpy(dtype=float),
        "M": frame.loc[:, list(law.MEDIATORS)].to_numpy(dtype=float),
        "A": frame["A"].to_numpy(dtype=float),
        "Y": frame["Y"].to_numpy(dtype=float),
    }
    if model.has_z:
        data["Z"] = frame["Z"].to_numpy(dtype=float)
    n = len(data["Y"])
    rng = np.random.default_rng(seed)
    fits = {}
    for name, contrast in CONTRASTS.items():
        drawn = rng.permutation(np.arange(n) % law.N_FOLDS)
        fits[name] = contrast_fit(
            model, data, drawn if folds is None else folds[name], contrast, bound
        )
    out = {name: (fit[0], float(np.sqrt(fit[1]))) for name, fit in fits.items()}
    for effect, label in zip(EFFECT_BLOCKS, law.effect_names(model), strict=True):
        first, second = EFFECT_BLOCKS[effect]
        eif = fits[first][2] - fits[second][2]
        out[label] = (fits[first][0] - fits[second][0], float(np.sqrt(np.var(eif, ddof=1) / n)))
    return out


def decode_folds(text: str) -> np.ndarray:
    """A runner's ``fold_ids`` string (one character per row, ``"a"`` for fold 1) as an array."""
    return np.frombuffer(text.encode("ascii"), dtype=np.uint8).astype(int) - ord("a")


#: The largest difference :func:`fold_parity` accepts between R and the mirror on R's folds:
#: both iterate their GLMs and tilts to a tolerance (R ``glm2`` to its deviance rule).
FOLD_PARITY_TOLERANCE = 1e-6


def fold_parity(cache: Path) -> pd.DataFrame:
    """The mirror refitted on ``medoutcon``'s own folds, against R's rows, from a smoke cache.

    Reads each scenario's input archive (``samples__<scenario>.csv.gz``) and R's rows
    (``reference-results__<scenario>.csv``, written with :data:`FOLDS_ENV` set to ``1``) from
    ``cache``.  One row per (scenario, replicate, estimand): the R and mirror estimate and
    SE, their absolute differences, and on a contrast row the number of its folds whose
    training rows trigger :func:`label_swap` (the witness that a ``natural_order`` smoke
    exercised the swap the mirror restates; always 0 on sorted input and on ``S0``).
    """
    records = []
    for results in sorted(cache.glob("reference-results__*.csv")):
        scenario = results.stem.split("__", 1)[1]
        rows = pd.read_csv(results, float_precision="round_trip")
        if "fold_ids" not in rows:
            raise ValueError(f"{results} holds no fold_ids: rerun the smoke with {FOLDS_ENV}=1")
        samples = pd.read_csv(cache / f"samples__{scenario}.csv.gz", float_precision="round_trip")
        for replicate, held in rows.groupby("replicate"):
            frame = samples.loc[samples["replicate"] == replicate].sort_values("row")
            folds = {
                name: decode_folds(held.loc[held["estimand"] == name, "fold_ids"].iloc[0])
                for name in CONTRASTS
            }
            mirrored = mirror(frame.reset_index(drop=True), scenario, seed=0, folds=folds)
            z = frame["Z"].to_numpy() if "Z" in frame else None
            swaps = {
                name: 0
                if z is None
                else sum(label_swap(z[ids != k]) for k in range(int(ids.max()) + 1))
                for name, ids in folds.items()
            }
            for _, row in held.iterrows():
                estimate, std_error = mirrored[row["estimand"]]
                records.append(
                    {
                        "scenario": scenario,
                        "replicate": int(replicate),
                        "estimand": row["estimand"],
                        "r_estimate": row["estimate"],
                        "mirror_estimate": estimate,
                        "r_std_error": row["std_error"],
                        "mirror_std_error": std_error,
                        "estimate_difference": abs(row["estimate"] - estimate),
                        "std_error_difference": abs(row["std_error"] - std_error),
                        "swapped_folds": swaps.get(row["estimand"], 0),
                    }
                )
    return pd.DataFrame.from_records(records)


Mirror = Callable[[pd.DataFrame, str], dict[str, tuple[float, float]]]


if __name__ == "__main__":
    # python -m tests.studies.mediation_static_reference CACHE [--expect-swaps]: the smoke's
    # fold-parity check; --expect-swaps (the natural_order arm) also needs a swapped fold.
    table = fold_parity(Path(sys.argv[1]))
    if table.empty:
        print(f"no reference-results__*.csv rows with fold_ids under {sys.argv[1]}")
        sys.exit(1)
    print(table.to_string(index=False))
    worst = table[["std_error_difference", "estimate_difference"]].max()
    swapped = table.loc[table["swapped_folds"] > 0]
    print(f"largest differences: std_error {worst.iloc[0]:.3g}, estimate {worst.iloc[1]:.3g}")
    print(f"swapped folds: {int(table['swapped_folds'].sum())} in {len(swapped)} contrast fits")
    passed = bool((worst <= FOLD_PARITY_TOLERANCE).all())
    if "--expect-swaps" in sys.argv[2:]:
        passed = passed and len(swapped) > 0
    sys.exit(0 if passed else 1)
