r"""Clustered laws at unequal cluster sizes, and their exact truths.

Two laws serve ``clustered-unequal-cvtmle``, ``clustered-few-cluster-tmle`` and the unit tests
of the cluster-ratio variance.

**The informative law.** It keeps the propensity and the main terms of
``cleverly.datasets.clustered_dgp(family="binomial")``, and it adds the cluster size. The size
:math:`N_j` is uniform on ``{2, ..., 18}``, with mean 10. Its finite support is Assumption 1(b)
of Wang, Park, Small and Li (2024). With :math:`s(N)=(N-10)/\sqrt{24}`, the outcome logit adds
:math:`\delta\,s(N)+\gamma\,a\,s(N)`. The size does not enter the propensity, so it does not
confound. ``W1`` and ``W2`` are row-level standard normals. The third latent is a cluster-level
standard normal, shared within the cluster and hidden from the fit, as in ``clustered_dgp``. The
declared law sets its arm-by-latent coefficient to 0, where ``clustered_dgp`` has 8, and sets
:math:`\delta=1` and :math:`\gamma=-3`.

**Why these values (declared before any registered run).** The plan's first pilot rule asked
for :math:`|\mathrm{ATE}_I-\mathrm{ATE}_C|` of at least 8 pilot standard deviations of the
stacked ATE at 200 clusters, from :math:`\gamma\in\{0.5,1,1.5,2\}` at :math:`\delta=0.5`.
No value reached it (0.80, 0.52, 0.20 and 0.11 SD). The coefficient 8 blurs arm 1 and dominates
the spread, and a size-driven gap and the between-cluster spread both scale with the size
effect, so the ratio levels off near :math:`\sqrt{J}` times a constant. The orchestrator
declared option (a): keep the binary outcome, drop the effect modifier, and require 4 pilot SDs.
The ``*_truth`` controls of ``estimand_weighting`` need only about 2.5 SD for a 99% upper
coverage bound below 0.50. :data:`GAMMA_PILOT` records the pilot.

The row-weighted mean is :math:`\mu_I(a)=E\{N\,m_a(N)\}/E(N)`, and the cluster-average mean is
:math:`\mu_C(a)=E\{m_a(N)\}`, where :math:`m_a(N)` is the mean outcome under arm ``a`` in a
cluster of size ``N``. The two coincide at :math:`\delta=\gamma=0`.

**The cluster-level covariate law.** ``W1`` is shared within a cluster, ``W2`` is row level,
and every cluster holds the same number of rows. The plug-in part of the curve then carries the
cluster effect. It is the law of the X24 review probe that found the fold-evaluated variance
defect.

**The share keywords.** ``few-cluster-point-estimands`` (X54 (l)) adds a cluster-level observed
covariate :math:`V_j \sim N(0, 1)`, which the fit reads as the column ``V``. It enters the
propensity logit with ``share_propensity`` and the outcome logit with
:math:`\texttt{share\_outcome}\,V + \texttt{share\_modifier}\,a V`. :math:`V` makes the
treated share vary across clusters and move with the cluster's outcome level, which is what
separates the cluster sums of the ATT from the ATE's, and the :math:`aV` term makes the ATT and the
ATC differ. Every keyword defaults to 0, and at 0 the draw consumes no extra random numbers, so
each registered draw is unchanged. ``share_level="row"`` draws :math:`V` per row instead, with the
same marginal; a row's joint law of :math:`(W_1, W_2, V, W_3)` is then unchanged, so its
population truths are the cluster-level law's.

Truths are exact sums over ``N`` and one-dimensional integrals. The latents are independent
standard normals that enter the logit linearly, so their sum given ``N`` and the arm is one
normal, and each mean is a logistic-normal integral. Gauss-Hermite tensor quadrature in the
three latents converges slowly when the arm-by-latent coefficient is 8, because it makes the
integrand steep. ``tests/unit/test_cluster_ratio_variance.py`` checks that two integration
tolerances agree, and that a tensor quadrature agrees to its own accuracy.
"""

from __future__ import annotations

import functools
from typing import Final

import numpy as np
import pandas as pd
from scipy import integrate
from scipy.special import expit
from scipy.stats import norm

#: The support of the cluster size of the informative law.
SIZES: Final[np.ndarray] = np.arange(2, 19)
#: The mean and the variance of the uniform size on ``SIZES``.
SIZE_MEAN: Final[float] = 10.0
SIZE_VARIANCE: Final[float] = 24.0
#: The size coefficient of the outcome logit in both arms.
DELTA: Final[float] = 1.0
#: The arm-by-size coefficient. The declared pilot sets it; see :data:`GAMMA_PILOT`.
GAMMA: Final[float] = -3.0
#: The separation the pilot must establish, in pilot standard deviations of the stacked ATE.
REQUIRED_SEPARATION: Final[float] = 4.0
#: The record of the pilot that set :data:`GAMMA`, written before any registered run.
GAMMA_PILOT: Final[str] = (
    "200 draws, a stream seeded from 20261012, 200 clusters, stacked five-fold ATE with the "
    "exact propensity: delta = 1, gamma = -3 gives ATE_I - ATE_C = -0.2480 and pilot SD 0.0386, "
    "6.42 SD (required 4); reported SE / SD 1.012, IID SE / SD 0.593, bias / SD +0.059. "
    "Measured beside it: gamma = -2 gives 5.69 SD and gamma = -4 gives 6.44 SD with bias / SD "
    "-0.13"
)
#: The arm-by-latent coefficient of the declared law. ``clustered_dgp(family="binomial")`` has
#: 8; the declared law has 0. The unit tests and probes pass other values explicitly.
EFFECT_MODIFIER: Final[float] = 0.0
#: The main latent coefficient: the cluster latent's coefficient in the untreated arm. Every
#: registered law has 0.6; the arm-mean laws of ``few-cluster-arm-means`` pass another value so
#: that each arm carries a cluster effect.
LATENT: Final[float] = 0.6
#: The absolute and relative tolerances of the one-dimensional truth integrals.
TRUTH_TOLERANCE: Final[float] = 1e-13
#: Rows per cluster of the cluster-level covariate law.
COVARIATE_LAW_ROWS: Final[int] = 30


def size_score(size: np.ndarray) -> np.ndarray:
    """The standardized cluster size :math:`(N - 10) / \\sqrt{24}`."""
    return (np.asarray(size, dtype=float) - SIZE_MEAN) / np.sqrt(SIZE_VARIANCE)


def informative_propensity(
    w1: np.ndarray,
    w2: np.ndarray,
    v: np.ndarray | None = None,
    *,
    share_propensity: float = 0.0,
) -> np.ndarray:
    """The propensity of ``clustered_dgp``, which the size does not enter.

    ``v`` is the cluster covariate of the share keywords; it enters with ``share_propensity``.
    """
    logit = 0.3 * w1 + 0.6 * w2
    if share_propensity:
        if v is None:
            raise ValueError("share_propensity needs the cluster covariate v")
        logit = logit + share_propensity * v
    return np.asarray(expit(logit), dtype=float)


def informative_mean(
    w1: np.ndarray,
    w2: np.ndarray,
    w3: np.ndarray,
    a: float | np.ndarray,
    size: np.ndarray,
    *,
    delta: float,
    gamma: float,
    effect_modifier: float = EFFECT_MODIFIER,
    latent: float = LATENT,
    v: np.ndarray | None = None,
    share_outcome: float = 0.0,
    share_modifier: float = 0.0,
) -> np.ndarray:
    """The outcome mean of the informative law; ``v`` is the cluster covariate of the share keywords."""
    score = size_score(size)
    logit = (
        -0.4
        + 0.8 * a
        + 0.5 * w1
        + 0.3 * w2
        + latent * w3
        + effect_modifier * a * w3
        + delta * score
        + gamma * a * score
    )
    if share_outcome or share_modifier:
        if v is None:
            raise ValueError("share_outcome and share_modifier need the cluster covariate v")
        logit = logit + (share_outcome + share_modifier * a) * v
    return np.asarray(expit(logit), dtype=float)


def draw_informative(
    n_clusters: int,
    rng: np.random.Generator,
    *,
    delta: float = DELTA,
    gamma: float = GAMMA,
    effect_modifier: float = EFFECT_MODIFIER,
    sizes: np.ndarray | None = None,
    latent: float = LATENT,
    share_propensity: float = 0.0,
    share_outcome: float = 0.0,
    share_modifier: float = 0.0,
    share_level: str = "cluster",
) -> pd.DataFrame:
    """One sample of ``n_clusters`` independent clusters of the informative law.

    ``sizes`` fixes the cluster sizes, for an equal-size control. ``None`` draws them.
    The frame holds ``Y``, ``A``, ``W1``, ``W2``, ``cluster`` and ``size``, the row count
    of the row's cluster. When a share keyword is nonzero it also holds ``V``, drawn per cluster,
    or per row under ``share_level="row"``, after the latent and before the treatment.
    """
    if share_level not in ("cluster", "row"):
        raise ValueError(f"share_level must be 'cluster' or 'row', not {share_level!r}")
    shared = bool(share_propensity or share_outcome or share_modifier)
    drawn = (
        rng.integers(int(SIZES.min()), int(SIZES.max()) + 1, size=n_clusters)
        if sizes is None
        else np.asarray(sizes, dtype=int)
    )
    cluster = np.repeat(np.arange(n_clusters), drawn)
    rows = cluster.size
    w1 = rng.normal(size=rows)
    w2 = rng.normal(size=rows)
    w3 = rng.normal(size=n_clusters)[cluster]
    v = None
    if shared:
        v = (
            rng.normal(size=n_clusters)[cluster]
            if share_level == "cluster"
            else rng.normal(size=rows)
        )
    size = drawn[cluster].astype(float)
    a = rng.binomial(
        1, informative_propensity(w1, w2, v, share_propensity=share_propensity)
    ).astype(float)
    mean = informative_mean(
        w1,
        w2,
        w3,
        a,
        size,
        delta=delta,
        gamma=gamma,
        effect_modifier=effect_modifier,
        latent=latent,
        v=v,
        share_outcome=share_outcome,
        share_modifier=share_modifier,
    )
    y = rng.binomial(1, mean).astype(float)
    columns = {"Y": y, "A": a, "W1": w1, "W2": w2}
    if v is not None:
        columns["V"] = v
    return pd.DataFrame({**columns, "cluster": cluster, "size": size})


def logistic_normal_mean(center: float, scale: float, tolerance: float = TRUTH_TOLERANCE) -> float:
    r""":math:`E\{\operatorname{expit}(c + \sigma Z)\}` for a standard normal :math:`Z`.

    Every truth here reduces to this one-dimensional integral. Each latent enters the logit
    linearly and the latents are independent standard normals, so their sum is one normal.
    """

    def integrand(z: float) -> float:
        return float(expit(center + scale * z) * norm.pdf(z))

    value, _ = integrate.quad(
        integrand, -np.inf, np.inf, epsabs=tolerance, epsrel=tolerance, limit=400
    )
    return float(value)


@functools.cache
def size_means(
    delta: float,
    gamma: float,
    effect_modifier: float = EFFECT_MODIFIER,
    tolerance: float = TRUTH_TOLERANCE,
    latent: float = LATENT,
    share_outcome: float = 0.0,
    share_modifier: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """``m_0(N)`` and ``m_1(N)`` on :data:`SIZES`.

    Given ``N`` and the arm, the logit is a constant plus
    :math:`0.5 W_1 + 0.3 W_2 + (s + t a) V + (c + k a) W_3`, a normal with variance
    :math:`0.34 + (s + t a)^2 + (c + k a)^2`, where :math:`c` is the main latent coefficient (0.6
    on every registered law), :math:`k` the effect modifier, and :math:`s` and :math:`t` the
    share keywords ``share_outcome`` and ``share_modifier`` (0 on every registered law).
    """
    by_arm = []
    for arm in (0.0, 1.0):
        scale = float(
            np.sqrt(
                0.5**2
                + 0.3**2
                + (share_outcome + share_modifier * arm) ** 2
                + (latent + effect_modifier * arm) ** 2
            )
        )
        centers = -0.4 + 0.8 * arm + (delta + gamma * arm) * size_score(SIZES)
        by_arm.append(np.array([logistic_normal_mean(float(c), scale, tolerance) for c in centers]))
    return by_arm[0], by_arm[1]


def informative_truth(
    delta: float = DELTA,
    gamma: float = GAMMA,
    effect_modifier: float = EFFECT_MODIFIER,
    tolerance: float = TRUTH_TOLERANCE,
    latent: float = LATENT,
    share_outcome: float = 0.0,
    share_modifier: float = 0.0,
) -> dict[str, float]:
    r"""The row-weighted and the cluster-average truths of the informative law.

    Keys ``ey0``, ``ey1`` and ``ate`` are the row-weighted :math:`\mu_I`. Keys with the
    suffix ``_cluster`` are the cluster-average :math:`\mu_C`. The propensity does not enter
    them, so ``share_propensity`` is not a keyword here; :func:`treated_truth` reads it.
    """
    m0, m1 = size_means(
        delta, gamma, effect_modifier, tolerance, latent, share_outcome, share_modifier
    )
    size = SIZES.astype(float)
    individual = {"ey0": float(size @ m0 / size.sum()), "ey1": float(size @ m1 / size.sum())}
    cluster = {"ey0": float(m0.mean()), "ey1": float(m1.mean())}
    return {
        "ey0": individual["ey0"],
        "ey1": individual["ey1"],
        "ate": individual["ey1"] - individual["ey0"],
        "ey0_cluster": cluster["ey0"],
        "ey1_cluster": cluster["ey1"],
        "ate_cluster": cluster["ey1"] - cluster["ey0"],
    }


#: The nodes per axis of the tensor Gauss-Legendre rule of :func:`treated_truth`.
TREATED_NODES: Final[int] = 400
#: The half-width, in standard deviations, of that rule's square.
TREATED_HALF_WIDTH: Final[float] = 12.0


@functools.cache
def _legendre_rule(nodes: int, half_width: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes on ``[-half_width, half_width]``, with the normal density folded in."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    z = half_width * x
    return z, half_width * w * norm.pdf(z)


def _propensity_weighted_mean(
    center: float,
    scale: float,
    covariance: float,
    propensity_scale: float,
    nodes: int = TREATED_NODES,
) -> float:
    r""":math:`E\{\operatorname{expit}(L_1)\operatorname{expit}(L_2)\}` for a bivariate normal pair.

    :math:`L_1` is the propensity logit, centred with standard deviation ``propensity_scale``;
    :math:`L_2` has mean ``center``, standard deviation ``scale`` and covariance ``covariance``
    with :math:`L_1`. Writing :math:`L_1 = \sigma_1 Z_1` and :math:`L_2 = c + (\sigma_{12}/\sigma_1)
    Z_1 + \tau Z_2` with independent standard normals, the integrand is analytic in a strip
    about the real axis in each variable, so a tensor Gauss-Legendre rule on
    :math:`[-12, 12]^2` converges geometrically (the normal mass outside is below
    :math:`10^{-32}`). ``tests/unit/test_few_cluster_confirm.py`` checks two node counts agree.
    """
    slope = covariance / propensity_scale
    rest = float(np.sqrt(max(scale**2 - slope**2, 0.0)))
    z, w = _legendre_rule(nodes, TREATED_HALF_WIDTH)
    outer = expit(propensity_scale * z)
    inner = expit(center + slope * z[:, None] + rest * z[None, :]) @ w
    return float(np.sum(w * outer * inner))


@functools.cache
def treated_truth(
    delta: float = DELTA,
    gamma: float = GAMMA,
    effect_modifier: float = EFFECT_MODIFIER,
    latent: float = LATENT,
    share_propensity: float = 0.0,
    share_outcome: float = 0.0,
    share_modifier: float = 0.0,
    nodes: int = TREATED_NODES,
) -> dict[str, float]:
    r"""The row-weighted ATT and ATC of the informative law.

    :math:`\mathrm{ATT} = E\{N g (m_1 - m_0)\} / E\{N g\}` over clusters, where
    :math:`g = \operatorname{expit}(0.3 W_1 + 0.6 W_2 + p V)` and :math:`m_a` is the outcome
    mean given every covariate and the latent; the ATC uses :math:`1 - g`. The size enters
    neither :math:`g` nor the joint law of the covariates, so the size sum is the one of
    :func:`informative_truth`. Given ``N`` and the arm, the propensity logit and the outcome
    logit are a bivariate normal pair with covariance :math:`0.5 \cdot 0.3 + 0.3 \cdot 0.6 +
    p (s + t a)`, which :func:`_propensity_weighted_mean` integrates.
    ``nodes`` sets that rule's nodes per axis.
    """
    propensity_scale = float(np.sqrt(0.3**2 + 0.6**2 + share_propensity**2))
    treated_share = logistic_normal_mean(0.0, propensity_scale)
    weights = SIZES.astype(float) / SIZES.sum()
    m0, m1 = size_means(
        delta, gamma, effect_modifier, TRUTH_TOLERANCE, latent, share_outcome, share_modifier
    )
    treated = {}
    for arm in (0.0, 1.0):
        modifier = share_outcome + share_modifier * arm
        scale = float(
            np.sqrt(0.5**2 + 0.3**2 + modifier**2 + (latent + effect_modifier * arm) ** 2)
        )
        covariance = 0.5 * 0.3 + 0.3 * 0.6 + share_propensity * modifier
        centers = -0.4 + 0.8 * arm + (delta + gamma * arm) * size_score(SIZES)
        treated[arm] = np.array(
            [
                _propensity_weighted_mean(float(c), scale, covariance, propensity_scale, nodes)
                for c in centers
            ]
        )
    effect_treated = float(weights @ (treated[1.0] - treated[0.0]))
    effect_all = float(weights @ (m1 - m0))
    return {
        "att": effect_treated / treated_share,
        "atc": (effect_all - effect_treated) / (1.0 - treated_share),
    }


def covariate_propensity(w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """The propensity of the cluster-level covariate law."""
    return np.asarray(expit(0.3 * w1 + 0.3 * w2), dtype=float)


def covariate_mean(w1: np.ndarray, w2: np.ndarray, a: float | np.ndarray) -> np.ndarray:
    """The outcome mean of the cluster-level covariate law."""
    return np.asarray(expit(-0.2 + 0.5 * a + 2.0 * w1 + 0.3 * w2), dtype=float)


def draw_cluster_covariate(
    n_clusters: int, rng: np.random.Generator, *, rows: int = COVARIATE_LAW_ROWS
) -> pd.DataFrame:
    """One sample of the cluster-level covariate law: ``W1`` shared within a cluster."""
    cluster = np.repeat(np.arange(n_clusters), rows)
    w1 = rng.normal(size=n_clusters)[cluster]
    w2 = rng.normal(size=cluster.size)
    a = rng.binomial(1, covariate_propensity(w1, w2)).astype(float)
    y = rng.binomial(1, covariate_mean(w1, w2, a)).astype(float)
    return pd.DataFrame({"Y": y, "A": a, "W1": w1, "W2": w2, "cluster": cluster})


@functools.cache
def covariate_truth(tolerance: float = TRUTH_TOLERANCE) -> dict[str, float]:
    """``ey0``, ``ey1`` and ``ate`` of the cluster-level covariate law.

    The logit is a constant plus :math:`2 W_1 + 0.3 W_2`, a normal with variance 4.09.
    """
    scale = float(np.sqrt(2.0**2 + 0.3**2))
    ey0 = logistic_normal_mean(-0.2, scale, tolerance)
    ey1 = logistic_normal_mean(0.3, scale, tolerance)
    return {"ey0": ey0, "ey1": ey1, "ate": ey1 - ey0}
