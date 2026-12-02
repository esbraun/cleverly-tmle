r"""The point laws of ``few-cluster-point-estimands`` (X54 (l), S-l1), their draws and exact truths.

Every law is the informative law of :mod:`tests.studies.clustered_unequal_laws` with the share
covariate :math:`V`: row covariates :math:`W_1, W_2 \sim N(0, 1)`, a cluster covariate
:math:`V_j \sim N(0, 1)` the fit reads, a hidden cluster latent :math:`u_j \sim N(0, 1)`, and
the cluster size :math:`N_j` (10 on the ``equal10_*`` laws; uniform on 2 to 18 on the
``unequal_*`` laws, with the size terms :math:`\delta s(N) + \gamma a s(N)`, :math:`\delta = 1`,
:math:`\gamma = -3`). Given the size and the arm, the outcome logit is

.. math::

    x_a = -0.4 + t_a + (\delta + \gamma a) s(N) + (0.5 + b_{a1}) W_1 + (0.3 + b_{a2}) W_2
          + (0.5 + b_{a3}) V + (c + m_a) u,

linear in the jointly normal :math:`G = (W_1, W_2, V, u)`. :class:`PointLaw` holds the arm terms
:math:`t_a`, the arm slopes :math:`b_a`, the latent coefficients :math:`c` and :math:`m_a`, and
the treatment mechanism (plan 5.1):

- the **share** laws (``equal10_share``, ``unequal_share``): :math:`t_1 = 0.8`,
  :math:`b_1 = (0, 0, 0.8)`, :math:`c = -4`, :math:`m_1 = 8`, propensity
  :math:`\operatorname{expit}(0.3 W_1 + 0.6 W_2 + 0.8 V)`; the confirmation's laws
  (``few_cluster_confirm.LAWS``), whose truths this module reproduces (a test pins it);
- the **rule** laws: the share law with :math:`t_1 = 0` and :math:`b_1 = (4, 0, 0)`, at the
  share latent (``*_rule``), at the ATE laws' :math:`c = 3, m_1 = 0` (``*_ruleweak``), and with
  :math:`b_1 = (-4, 0, 0)` (``*_ruleanti``);
- ``equal10_crd``: the share law with 5 of every cluster's 10 rows treated by complete
  randomization, propensity 0.5;
- the **three-arm** laws (``*_share3``): multinomial logits :math:`(0, 0.3 W_1 + 0.4 V,
  0.6 W_2 + 0.8 V)`, :math:`t = (0, 0.5, 0.8)`, :math:`m = (0, 4, 8)` and arm slopes on
  :math:`V` of :math:`(0, 0.4, 0.8)`, so arm 2 is the share law's arm 1 and arm 1 sits half way
  (the plan leaves the :math:`aV` terms of the middle arm open; this declares them);
- the **dose** laws (``*_dose``): :math:`A \mid W, V \sim N(0.3 W_1 + 0.6 W_2 + 0.8 V, 1)`, the
  treatment terms :math:`0.8 A + 0.3 A V` and the latent term
  :math:`(c + m_d A/\sigma_A) u` with :math:`c = -4`, :math:`m_d = 4`,
  :math:`\sigma_A = \sqrt{2.09}`;
- the **strata** laws (``*_strata``): the share law with ``S_row`` (half the rows of each
  cluster, :math:`W_1 \mid S_{row} = s \sim N(\pm 0.8, 0.6^2)`) and ``S_cluster`` (half the
  clusters, :math:`V \mid S_{cluster} = s \sim N(\pm 0.8, 0.6^2)`).

**Truths.** Every target is a row-weighted mean (the sizes weighted by :math:`N`) of
:math:`E[f(L)\,\operatorname{expit}(x_a)]` for a treatment weight :math:`f` of a linear index
:math:`L` of :math:`G` (1 for an arm mean, the propensity for the natural course, a rule's
indicator, a stochastic or tilted probability). :math:`(L, x_a)` is bivariate normal, so with
:math:`L` standardized the expectation is a two-dimensional integral of a smooth integrand over
:math:`z_1` (the whole line, or the half-line of a rule) and :math:`z_2`, which
:func:`weighted_mean` takes by tensor Gauss-Legendre on :math:`[-12, 12]` (the rule's half-line
cut at its end). Working-model and projection coefficients read the arm means given
:math:`W_1` and solve the population estimating equations on the same rule in :math:`W_1`.
The dose laws' outcome is bilinear in :math:`A` and :math:`(V, u)`, so their shift means
condition on :math:`(V, u)` (a tensor rule) and integrate the rest, which is normal given them.
``tests/unit/test_few_cluster_point_laws.py`` checks every truth against a Monte Carlo of the
draw and two node counts against each other (test 10).
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import Final

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr

from tests.studies import clustered_unequal_laws as laws

#: Rows per cluster on the equal-size laws.
EQUAL_ROWS: Final[int] = 10
#: The outcome logit's intercept and its coefficients on (W1, W2, V).
INTERCEPT: Final[float] = -0.4
OUTCOME: Final[tuple[float, float, float]] = (0.5, 0.3, 0.5)
#: The propensity logit's coefficients on (W1, W2, V).
PROPENSITY: Final[tuple[float, float, float]] = (0.3, 0.6, 0.8)
#: The three-arm multinomial logits' coefficients on (W1, W2, V), arm 0 the reference.
THREE_ARM_PROPENSITY: Final[tuple[tuple[float, float, float], ...]] = (
    (0.0, 0.0, 0.0),
    (0.3, 0.0, 0.4),
    (0.0, 0.6, 0.8),
)
#: The dose laws' treatment: mean coefficients on (W1, W2, V), and its marginal SD.
DOSE_MEAN: Final[tuple[float, float, float]] = (0.3, 0.6, 0.8)
DOSE_SD: Final[float] = float(np.sqrt(0.3**2 + 0.6**2 + 0.8**2 + 1.0))
#: The dose laws' outcome terms: 0.8 A + 0.3 A V, latent (c + m_d A / sigma_A) u.
DOSE_MAIN: Final[float] = 0.8
DOSE_BY_V: Final[float] = 0.3
DOSE_LATENT: Final[float] = 4.0
#: The strata laws' shift and SD of the stratified covariate given the stratum.
STRATUM_SHIFT: Final[float] = 0.8
STRATUM_SD: Final[float] = 0.6
#: Gauss-Legendre nodes per axis, and the half-width in SDs, of every truth's rule.
NODES: Final[int] = 400
HALF_WIDTH: Final[float] = 12.0


@dataclasses.dataclass(frozen=True)
class PointLaw:
    """One S-l1 point law.

    Parameters
    ----------
    name : str
        The law's name.
    equal : bool
        ``True`` for :data:`EQUAL_ROWS` rows per cluster and no size terms.
    latent : float
        The latent coefficient :math:`c` of every arm.
    arm_terms : tuple of float
        :math:`t_a` per arm.
    arm_latent : tuple of float
        :math:`m_a` per arm.
    arm_slopes : tuple of tuple of float
        :math:`b_a`, each arm's added coefficients on :math:`(W_1, W_2, V)`.
    treatment : str
        ``"binary"``, ``"crd"`` (complete randomization of half of each cluster),
        ``"three"`` or ``"dose"``.
    strata : bool
        ``True`` for the strata laws' ``S_row`` and ``S_cluster`` columns.
    shared : bool
        ``True`` when :math:`V` enters the law (0.5 in the outcome logit, 0.8 in the
        propensity); ``False`` for part (k)'s laws, which the fit reads without :math:`V`.
    dose_latent : float
        :math:`m_d`, the dose laws' latent coefficient per dose SD (:data:`DOSE_LATENT`; the
        clause-1 latent steps of :data:`DOSE_STEP_LAWS` raise it).
    """

    name: str
    equal: bool
    latent: float
    arm_terms: tuple[float, ...]
    arm_latent: tuple[float, ...]
    arm_slopes: tuple[tuple[float, float, float], ...]
    treatment: str = "binary"
    strata: bool = False
    shared: bool = True
    dose_latent: float = DOSE_LATENT

    @property
    def outcome(self) -> np.ndarray:
        """The outcome logit's coefficients on (W1, W2, V) common to every arm."""
        return np.array(OUTCOME) * np.array([1.0, 1.0, float(self.shared)])

    @property
    def propensity(self) -> np.ndarray:
        """The propensity logit's coefficients on (W1, W2, V)."""
        return np.array(PROPENSITY) * np.array([1.0, 1.0, float(self.shared)])

    @property
    def propensity_index(self) -> tuple[float, ...]:
        """The propensity index :math:`(\\ell_0, \\lambda)` on (W1, W2, V, u)."""
        return (0.0, *self.propensity.tolist(), 0.0)

    @property
    def covariates(self) -> tuple[str, ...]:
        """The columns the fit reads."""
        return ("W1", "W2", "V") if self.shared else ("W1", "W2")

    @property
    def arms(self) -> tuple[float, ...]:
        """The arm codes (none for a dose)."""
        return (
            () if self.treatment == "dose" else tuple(float(a) for a in range(len(self.arm_terms)))
        )

    @property
    def size_terms(self) -> tuple[float, float]:
        """:math:`(\\delta, \\gamma)`."""
        return (0.0, 0.0) if self.equal else (laws.DELTA, laws.GAMMA)


_SHARE_SLOPES = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.8))


def _share(name: str, equal: bool, **changes: object) -> PointLaw:
    base = PointLaw(name, equal, -4.0, (0.0, 0.8), (0.0, 8.0), _SHARE_SLOPES)
    return dataclasses.replace(base, **changes)  # type: ignore[arg-type]


def _rule(name: str, equal: bool, slope: float, latent: float, modifier: float) -> PointLaw:
    slopes = ((0.0, 0.0, 0.0), (slope, 0.0, 0.0))
    return PointLaw(name, equal, latent, (0.0, 0.0), (0.0, modifier), slopes)


def _part_k(name: str, equal: bool, latent: float, modifier: float) -> PointLaw:
    slopes = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return PointLaw(name, equal, latent, (0.0, 0.8), (0.0, modifier), slopes, shared=False)


#: Every S-l1 law by name (plan 5.1): part (k)'s ATE and arm-mean laws, whose truths these
#: reproduce (``few_cluster_arm_means.law_truth``), and the new ones.
LAWS: Final[dict[str, PointLaw]] = {
    law.name: law
    for law in (
        _part_k("equal10", True, laws.LATENT, 8.0),
        _part_k("unequal_informative", False, laws.LATENT, laws.EFFECT_MODIFIER),
        _part_k("equal10_arms", True, -4.0, 8.0),
        _part_k("unequal_arms", False, 3.0, laws.EFFECT_MODIFIER),
        _share("equal10_share", True),
        _share("unequal_share", False),
        _share("equal10_crd", True, treatment="crd"),
        _rule("equal10_rule", True, 4.0, -4.0, 8.0),
        _rule("unequal_rule", False, 4.0, -4.0, 8.0),
        _rule("equal10_ruleweak", True, 4.0, 3.0, 0.0),
        _rule("unequal_ruleweak", False, 4.0, 3.0, 0.0),
        _rule("equal10_ruleanti", True, -4.0, -4.0, 8.0),
        _rule("unequal_ruleanti", False, -4.0, -4.0, 8.0),
        *(
            _share(
                name,
                equal,
                treatment="three",
                arm_terms=(0.0, 0.5, 0.8),
                arm_latent=(0.0, 4.0, 8.0),
                arm_slopes=((0.0, 0.0, 0.0), (0.0, 0.0, 0.4), (0.0, 0.0, 0.8)),
            )
            for name, equal in (("equal10_share3", True), ("unequal_share3", False))
        ),
        *(
            _share(name, equal, treatment="dose", arm_terms=(), arm_latent=(), arm_slopes=())
            for name, equal in (("equal10_dose", True), ("unequal_dose", False))
        ),
        _share("equal10_strata", True, strata=True),
        _share("unequal_strata", False, strata=True),
    )
}
#: The dose laws' clause-1 latent steps (plan 5.0 and 5.1): :math:`|c|` and :math:`m_d` up by
#: :data:`DOSE_STEP` per step, twice at most. Pilot laws only: a step whose pilot licenses
#: clause 1 for the ``shift_*`` kinds replaces the dose laws; after the last, the terminal rule.
DOSE_STEP: Final[float] = 2.0
DOSE_STEP_LAWS: Final[dict[str, str]] = {
    f"{base}_step{step}": base for step in (1, 2) for base in ("equal10_dose", "unequal_dose")
}
LAWS.update(
    {
        name: dataclasses.replace(
            LAWS[base],
            name=name,
            latent=LAWS[base].latent - DOSE_STEP * int(name[-1]),
            dose_latent=DOSE_LATENT + DOSE_STEP * int(name[-1]),
        )
        for name, base in DOSE_STEP_LAWS.items()
    }
)


def _stepped(base: PointLaw, step: int) -> PointLaw:
    """``base`` after ``step`` clause-1 latent steps (S-l1 design review, point 2): a law
    with :math:`c < 0` and a modifier takes :math:`|c|` up by one per step and every
    :math:`m_a` scaled by the same factor, so each arm's latent :math:`c + m_a` keeps its sign
    and ratio (the cancelling laws keep :math:`|c| = |c + m_1|`); a law without the modifier
    (:math:`m = 0`) raises :math:`c` by one."""
    if not any(base.arm_latent):
        return dataclasses.replace(base, latent=base.latent + step)
    if base.latent < 0:
        factor = (abs(base.latent) + step) / abs(base.latent)
        return dataclasses.replace(
            base,
            latent=base.latent * factor,
            arm_latent=tuple(m * factor for m in base.arm_latent),
        )
    raise ValueError(f"{base.name}: no declared latent step")


#: The clause-1 latent steps of the keys that miss a licensed estimate on a size type (S-l1
#: design review, point 2), each a pilot law of the one option those keys read. A step that
#: licenses a key adds its law for that key only; the declared laws are unchanged.
CLAUSE_ONE_STEP_BASES: Final[dict[str, str]] = {
    "unequal_share": "plain",
    "equal10_rule": "learned_rule",
    "equal10_ruleanti": "learned_rule",
    "equal10_ruleweak": "learned_rule",
    "unequal_ruleweak": "learned_rule",
    "equal10_share3": "three_arm",
    "equal10_strata": "stratum_row",
}
CLAUSE_ONE_STEP_LAWS: Final[dict[str, str]] = {
    f"{base}_step{step}": base for step in (1, 2) for base in CLAUSE_ONE_STEP_BASES
}
LAWS.update(
    {
        name: dataclasses.replace(_stepped(LAWS[base], int(name[-1])), name=name)
        for name, base in CLAUSE_ONE_STEP_LAWS.items()
    }
)
#: Every pilot step law and its declared base law.
STEP_LAWS: Final[dict[str, str]] = {**DOSE_STEP_LAWS, **CLAUSE_ONE_STEP_LAWS}


# --------------------------------------------------------------------------------------- draws


def draw(law: str, clusters: int, seed: int) -> pd.DataFrame:
    """One draw of ``clusters`` clusters of ``law``.

    The frame holds ``Y``, ``A``, ``W1``, ``W2``, ``V`` (unread on part (k)'s laws),
    ``cluster`` and ``size``; the exact
    propensity columns (``g0`` and ``g1``, ``g2`` on the three-arm laws; none on the dose laws);
    and ``S_row`` and ``S_cluster`` on the strata laws.
    """
    spec = LAWS[law]
    rng = np.random.default_rng(seed)
    sizes = (
        np.full(clusters, EQUAL_ROWS)
        if spec.equal
        else rng.integers(int(laws.SIZES.min()), int(laws.SIZES.max()) + 1, size=clusters)
    )
    cluster = np.repeat(np.arange(clusters), sizes)
    rows = cluster.size
    u = rng.normal(size=clusters)[cluster]
    columns: dict[str, np.ndarray] = {}
    if spec.strata:
        s_cluster = np.zeros(clusters)
        s_cluster[rng.permutation(clusters)[: clusters // 2]] = 1.0
        s_row = np.zeros(rows)
        for j in range(clusters):
            members = np.flatnonzero(cluster == j)
            s_row[rng.permutation(members)[: members.size // 2]] = 1.0
        sign_v = 2.0 * s_cluster - 1.0
        v = (STRATUM_SHIFT * sign_v + STRATUM_SD * rng.normal(size=clusters))[cluster]
        w1 = STRATUM_SHIFT * (2.0 * s_row - 1.0) + STRATUM_SD * rng.normal(size=rows)
        columns.update(S_row=s_row, S_cluster=s_cluster[cluster])
    else:
        v = rng.normal(size=clusters)[cluster]
        w1 = rng.normal(size=rows)
    w2 = rng.normal(size=rows)
    covariates = np.column_stack([w1, w2, v])
    size = sizes[cluster].astype(float)
    if spec.treatment == "dose":
        a = covariates @ np.array(DOSE_MEAN) + rng.normal(size=rows)
        x = dose_logit(spec, a, covariates, u, size)
    else:
        probabilities = propensities(spec, covariates)
        if spec.treatment == "crd":
            a = np.zeros(rows)
            for j in range(clusters):
                members = np.flatnonzero(cluster == j)
                a[rng.permutation(members)[: members.size // 2]] = 1.0
        else:
            cumulative = np.cumsum(probabilities, axis=1)
            a = (rng.random(rows)[:, None] > cumulative[:, :-1]).sum(axis=1).astype(float)
        x = np.choose(
            a.astype(int), [arm_logit(spec, arm, covariates, u, size) for arm in spec.arms]
        )
        columns.update({f"g{int(arm)}": probabilities[:, int(arm)] for arm in spec.arms})
    y = rng.binomial(1, expit(x)).astype(float)
    return pd.DataFrame(
        {"Y": y, "A": a, "W1": w1, "W2": w2, "V": v, "cluster": cluster, "size": size, **columns}
    )


def propensities(spec: PointLaw, covariates: np.ndarray) -> np.ndarray:
    """The exact arm probabilities, one column per arm."""
    if spec.treatment == "crd":
        return np.full((len(covariates), 2), 0.5)
    if spec.treatment == "three":
        logits = covariates @ np.array(THREE_ARM_PROPENSITY).T
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        return np.asarray(weights / weights.sum(axis=1, keepdims=True))
    g = expit(covariates @ spec.propensity)
    return np.column_stack([1.0 - g, g])


def arm_logit(
    spec: PointLaw, arm: float, covariates: np.ndarray, u: np.ndarray, size: np.ndarray
) -> np.ndarray:
    """:math:`x_a` at rows ``covariates`` (W1, W2, V), latent ``u`` and cluster size ``size``."""
    a = int(arm)
    delta, gamma = spec.size_terms
    slopes = spec.outcome + np.array(spec.arm_slopes[a])
    return np.asarray(
        INTERCEPT
        + spec.arm_terms[a]
        + (delta + gamma * float(a > 0)) * laws.size_score(size)
        + covariates @ slopes
        + (spec.latent + spec.arm_latent[a]) * u
    )


def dose_logit(
    spec: PointLaw, dose: np.ndarray, covariates: np.ndarray, u: np.ndarray, size: np.ndarray
) -> np.ndarray:
    """The dose laws' outcome logit at dose ``dose``."""
    delta, _ = spec.size_terms
    v = covariates[:, 2]
    return np.asarray(
        INTERCEPT
        + delta * laws.size_score(size)
        + covariates @ spec.outcome
        + DOSE_MAIN * dose
        + DOSE_BY_V * dose * v
        + (spec.latent + spec.dose_latent * dose / DOSE_SD) * u
    )


# -------------------------------------------------------------------------------- quadrature


@functools.cache
def _legendre(nodes: int, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes on ``[low, high]`` with the standard normal density folded in."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    half = (high - low) / 2.0
    z = low + half * (x + 1.0)
    return z, half * w * np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


#: The logit range over which :func:`logistic_normal` integrates a wide normal; beyond it
#: :math:`\operatorname{expit}` is 0 or 1 to within :math:`e^{-40}`.
LOGIT_RANGE: Final[float] = 40.0


@functools.cache
def _plain_legendre(nodes: int, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(nodes)
    half = (high - low) / 2.0
    return low + half * (x + 1.0), half * w


def logistic_normal(
    center: np.ndarray, scale: float | np.ndarray, nodes: int = NODES
) -> np.ndarray:
    r""":math:`E\{\operatorname{expit}(c + \sigma Z)\}` at every center (and scale).

    Up to :math:`\sigma = 1` the rule runs over :math:`Z` on :math:`[-12, 12]`. Above it the
    integrand is steep in :math:`Z`, so the rule runs over the logit :math:`t = c + \sigma Z`
    on :math:`[-40, 40]`, where :math:`\operatorname{expit}` turns and the normal density of
    :math:`t` is flatter than it, and the mass above 40 enters as
    :math:`1 - \Phi\{(40 - c)/\sigma\}`.
    """
    center = np.asarray(center, dtype=float)
    scale = np.broadcast_to(np.asarray(scale, dtype=float), center.shape)
    out = np.empty(center.shape)
    narrow = scale <= 1.0
    if np.any(narrow):
        z, w = _legendre(nodes, -HALF_WIDTH, HALF_WIDTH)
        out[narrow] = expit(center[narrow][:, None] + scale[narrow][:, None] * z) @ w
    if np.any(~narrow):
        t, w = _plain_legendre(nodes, -LOGIT_RANGE, LOGIT_RANGE)
        c, sd = center[~narrow][:, None], scale[~narrow][:, None]
        density = np.exp(-0.5 * ((t - c) / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi))
        tail = 1.0 - ndtr((LOGIT_RANGE - c[:, 0]) / sd[:, 0])
        out[~narrow] = (expit(t) * density) @ w + tail
    return out


@dataclasses.dataclass(frozen=True)
class Gaussian:
    """The law of :math:`G = (W_1, W_2, V, u)`: independent normals with these means and SDs.

    Parameters
    ----------
    mean : tuple of float
        The four means.
    sd : tuple of float
        The four standard deviations.
    """

    mean: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    sd: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)


STANDARD: Final[Gaussian] = Gaussian()


@dataclasses.dataclass(frozen=True)
class Population:
    """The rows a truth averages over: a covariate law and the row weights of each size.

    Parameters
    ----------
    law : Gaussian
        The law of :math:`G`.
    sizes : tuple of float
        The cluster sizes.
    weights : tuple of float
        Each size's share of the rows.
    """

    law: Gaussian
    sizes: tuple[float, ...]
    weights: tuple[float, ...]


def weighted_mean(
    weight: Callable[[np.ndarray], np.ndarray] | None,
    index: Sequence[float],
    outcome: Sequence[float],
    law: Gaussian = STANDARD,
    *,
    above: float | None = None,
    nodes: int = NODES,
) -> float:
    r""":math:`E[f(L)\,\operatorname{expit}(x)]` for :math:`L = \ell_0 + \lambda^\top G` and
    :math:`x = \alpha + \beta^\top G`.

    ``index`` is :math:`(\ell_0, \lambda)` and ``outcome`` :math:`(\alpha, \beta)`, five numbers
    each. ``weight`` is :math:`f` on values of :math:`L` (``None`` for 1); ``above`` restricts
    the integral to :math:`L > ` ``above`` (a rule's half-space), which the rule cuts at its end
    rather than integrating a jump.
    """
    mean, sd = np.array(law.mean), np.array(law.sd)
    lam, beta = np.array(index[1:], dtype=float), np.array(outcome[1:], dtype=float)
    l_mean = float(index[0] + lam @ mean)
    l_sd = float(np.sqrt(np.sum((lam * sd) ** 2)))
    x_mean = float(outcome[0] + beta @ mean)
    x_var = float(np.sum((beta * sd) ** 2))
    covariance = float(np.sum(lam * beta * sd**2))
    if l_sd == 0.0:
        inside = above is None or l_mean > above
        f = 1.0 if weight is None else float(weight(np.array([l_mean]))[0])
        return float(inside * f * logistic_normal(np.array(x_mean), float(np.sqrt(x_var))))
    slope = covariance / l_sd
    rest = float(np.sqrt(max(x_var - slope**2, 0.0)))
    low = -HALF_WIDTH if above is None else max((above - l_mean) / l_sd, -HALF_WIDTH)
    if low >= HALF_WIDTH:
        return 0.0
    z, w = _legendre(nodes, low, HALF_WIDTH)
    f = np.ones_like(z) if weight is None else weight(l_mean + l_sd * z)
    return float(np.sum(w * f * logistic_normal(x_mean + slope * z, rest, nodes)))


# ----------------------------------------------------------------------------- the size sum


def population(spec: PointLaw, level: str | None = None, stratum: float = 1.0) -> Population:
    """The whole law's rows, or one stratum's (``level`` ``"row"`` or ``"cluster"``).

    Row weights are :math:`N / \\sum N` over the sizes on the unequal laws. ``S_row = 1`` holds
    :math:`\\lfloor N/2 \\rfloor` rows of a cluster and ``S_row = 0`` the rest, so the stratum's
    weights follow those counts; ``S_cluster`` halves the clusters and keeps the law's weights.
    The stratified covariate is :math:`N(\\pm 0.8, 0.6^2)` within the stratum.
    """
    sizes = np.array([float(EQUAL_ROWS)]) if spec.equal else laws.SIZES.astype(float)
    held = sizes.copy()
    law = STANDARD
    if level is not None:
        position = {"row": 0, "cluster": 2}[level]
        mean, sd = list(STANDARD.mean), list(STANDARD.sd)
        mean[position] = STRATUM_SHIFT * (2.0 * stratum - 1.0)
        sd[position] = STRATUM_SD
        law = Gaussian(tuple(mean), tuple(sd))  # type: ignore[arg-type]
        if level == "row":
            half = np.floor(sizes / 2.0)
            held = half if stratum == 1.0 else sizes - half
    return Population(law, tuple(sizes.tolist()), tuple((held / held.sum()).tolist()))


def outcome_index(spec: PointLaw, arm: float, size: float) -> tuple[float, ...]:
    """:math:`(\\alpha, \\beta)` of :math:`x_a` at ``size``, :math:`\\beta` on (W1, W2, V, u)."""
    a = int(arm)
    delta, gamma = spec.size_terms
    slopes = spec.outcome + np.array(spec.arm_slopes[a])
    alpha = (
        INTERCEPT
        + spec.arm_terms[a]
        + (delta + gamma * float(a > 0)) * float(laws.size_score(np.array(size)))
    )
    return (alpha, *slopes.tolist(), spec.latent + spec.arm_latent[a])


def _rows(spec: PointLaw, rows: Population | None) -> Population:
    return population(spec) if rows is None else rows


def arm_term(
    spec: PointLaw,
    arm: float,
    weight: Callable[[np.ndarray], np.ndarray] | None,
    index: Sequence[float],
    rows: Population | None = None,
    *,
    above: float | None = None,
    nodes: int = NODES,
) -> float:
    """The row-weighted :math:`E[f(L) h_a]`."""
    rows = _rows(spec, rows)
    return float(
        sum(
            p
            * weighted_mean(
                weight, index, outcome_index(spec, arm, n), rows.law, above=above, nodes=nodes
            )
            for n, p in zip(rows.sizes, rows.weights, strict=True)
        )
    )


def arm_mean(
    spec: PointLaw, arm: float, rows: Population | None = None, nodes: int = NODES
) -> float:
    """The row-weighted :math:`E[Y^a]`."""
    return arm_term(spec, arm, None, spec.propensity_index, rows, nodes=nodes)


def regime_mean(
    spec: PointLaw,
    weight: Callable[[np.ndarray], np.ndarray] | None,
    index: Sequence[float],
    rows: Population | None = None,
    *,
    above: float | None = None,
    nodes: int = NODES,
) -> float:
    """The mean under the regime treating with probability :math:`f(L)` (on :math:`L >`
    ``above`` only, when given): :math:`E[h_0] + E[f h_1] - E[f h_0]`."""
    treated = arm_term(spec, 1.0, weight, index, rows, above=above, nodes=nodes)
    control = arm_term(spec, 0.0, weight, index, rows, above=above, nodes=nodes)
    return arm_mean(spec, 0.0, rows, nodes) + treated - control


def _propensity(values: np.ndarray) -> np.ndarray:
    return np.asarray(expit(values))


def _identity(values: np.ndarray) -> np.ndarray:
    return np.ones_like(values)


def stochastic_weight(intercept: float) -> Callable[[np.ndarray], np.ndarray]:
    """:math:`q_b(1 \\mid W) = \\operatorname{expit}(b + 0.5 W_1)` on values of :math:`W_1`."""

    def weight(w1: np.ndarray) -> np.ndarray:
        return np.asarray(expit(intercept + 0.5 * w1))

    return weight


def ipsi_weight(delta: float) -> Callable[[np.ndarray], np.ndarray]:
    """Kennedy's incremental odds tilt of the propensity, on values of its logit."""

    def weight(index: np.ndarray) -> np.ndarray:
        g = expit(index)
        return np.asarray(delta * g / (delta * g + 1.0 - g))

    return weight


def tilt_weight(delta: float) -> Callable[[np.ndarray], np.ndarray]:
    """``RiskRatioTilt``: :math:`\\delta g` below 1, :math:`1 - (1 - g)/\\delta` above."""

    def weight(index: np.ndarray) -> np.ndarray:
        g = expit(index)
        return np.asarray(delta * g if delta <= 1.0 else 1.0 - (1.0 - g) / delta)

    return weight


#: :math:`W_1` as an index on (W1, W2, V, u).
W1_INDEX: Final[tuple[float, ...]] = (0.0, 1.0, 0.0, 0.0, 0.0)


def treated_share(spec: PointLaw, rows: Population, nodes: int = NODES) -> float:
    """:math:`E[g]` over the covariate law (the size does not enter the propensity)."""
    mean, sd = np.array(rows.law.mean), np.array(rows.law.sd)
    lam = np.array(spec.propensity_index[1:])
    return float(
        logistic_normal(np.array(lam @ mean), float(np.sqrt(np.sum((lam * sd) ** 2))), nodes)
    )


def binary_truth(
    spec: PointLaw, rows: Population | None = None, nodes: int = NODES
) -> dict[str, float]:
    """``ey0``, ``ey1``, ``ate``, ``att``, ``atc``, ``rr``, ``or``, ``ey_obs``, ``par``, ``paf``."""
    rows = _rows(spec, rows)
    ey0, ey1 = arm_mean(spec, 0.0, rows, nodes), arm_mean(spec, 1.0, rows, nodes)
    if spec.treatment == "crd":
        treated, control, share = 0.5 * ey1, 0.5 * ey0, 0.5
    else:
        treated = arm_term(spec, 1.0, _propensity, spec.propensity_index, rows, nodes=nodes)
        control = arm_term(spec, 0.0, _propensity, spec.propensity_index, rows, nodes=nodes)
        share = treated_share(spec, rows, nodes)
    observed = ey0 + treated - control
    att = (treated - control) / share
    atc = ((ey1 - ey0) - (treated - control)) / (1.0 - share)
    return {
        "ey0": ey0,
        "ey1": ey1,
        "ate": ey1 - ey0,
        "att": att,
        "atc": atc,
        "rr": ey1 / ey0,
        "or": (ey1 / (1.0 - ey1)) / (ey0 / (1.0 - ey0)),
        "ey_obs": observed,
        "par": observed - ey0,
        "paf": 1.0 - ey0 / observed,
    }


# ------------------------------------------------------------------- regimes and policies


#: The regime fit's rules: thresholds on :math:`W_1` (treat above), treated shares 0.2, 0.5, 0.8.
RULE_THRESHOLDS: Final[tuple[float, ...]] = (0.8416212335729143, 0.0, -0.8416212335729143)
#: The stochastic regimes' intercepts :math:`b` (treated shares 0.2, 0.5, 0.8).
STOCHASTIC_INTERCEPTS: Final[tuple[float, ...]] = (-1.45, 0.0, 1.45)


def rule_mean(
    spec: PointLaw, index: Sequence[float], rows: Population | None = None, nodes: int = NODES
) -> float:
    """The mean under :math:`1\\{L > 0\\}` for the index :math:`L` (pass the negated index for
    a rule that treats below 0)."""
    return regime_mean(spec, None, index, rows, above=0.0, nodes=nodes)


def regime_truth(
    spec: PointLaw, rows: Population | None = None, nodes: int = NODES
) -> dict[str, float]:
    """The ten regimes of the regime fit by label (plan 5.1)."""
    out = {"treat": arm_mean(spec, 1.0, rows, nodes), "never": arm_mean(spec, 0.0, rows, nodes)}
    for t in RULE_THRESHOLDS:
        out[f"w1 > {t:.4f}"] = rule_mean(spec, (-t, 1.0, 0.0, 0.0, 0.0), rows, nodes)
    for b in STOCHASTIC_INTERCEPTS:
        out[f"q {b:g}"] = regime_mean(spec, stochastic_weight(b), W1_INDEX, rows, nodes=nodes)
    out["w1 < 0"] = rule_mean(spec, (0.0, -1.0, 0.0, 0.0, 0.0), rows, nodes)
    # The adverse rule treats where the propensity index is below 0: 0.3 W1 + 0.6 W2 + 0.8 V
    # on the share laws, 0.3 W1 + 0.6 W2 on part (k)'s, so it reads only the fit's covariates.
    out["index < 0"] = rule_mean(spec, tuple(-c for c in spec.propensity_index), rows, nodes)
    return out


def ipsi_truth(
    spec: PointLaw, deltas: Sequence[float] = (1.0, 2.0, 0.5), nodes: int = NODES
) -> dict[float, float]:
    """The IPSI means by :math:`\\delta`."""
    return {
        d: regime_mean(spec, ipsi_weight(d), spec.propensity_index, nodes=nodes) for d in deltas
    }


def tilt_truth(
    spec: PointLaw, deltas: Sequence[float] = (1.0, 2.0, 0.5), nodes: int = NODES
) -> dict[float, float]:
    """The risk-ratio tilt means by :math:`\\delta`."""
    return {
        d: regime_mean(spec, tilt_weight(d), spec.propensity_index, nodes=nodes) for d in deltas
    }


# ------------------------------------------------------------- conditional on W1: MSM, projections


def arm_means_given_w1(spec: PointLaw, arm: float, w1: np.ndarray, rows: Population) -> np.ndarray:
    """The row-weighted :math:`E[Y^a \\mid W_1]` at ``w1``."""
    mean, sd = np.array(rows.law.mean), np.array(rows.law.sd)
    out = np.zeros_like(w1, dtype=float)
    for n, p in zip(rows.sizes, rows.weights, strict=True):
        alpha, *beta = outcome_index(spec, arm, n)
        beta_arr = np.array(beta)
        center = alpha + beta_arr[1:] @ mean[1:] + beta_arr[0] * w1
        scale = float(np.sqrt(np.sum((beta_arr[1:] * sd[1:]) ** 2)))
        out += p * logistic_normal(center, scale)
    return out


def _w1_rule(law: Gaussian, nodes: int) -> tuple[np.ndarray, np.ndarray]:
    z, w = _legendre(nodes, -HALF_WIDTH, HALF_WIDTH)
    return law.mean[0] + law.sd[0] * z, w


_INVERSE = {"identity": lambda eta: eta, "log": np.exp, "logit": expit}
_DERIVATIVE = {
    "identity": np.ones_like,
    "log": np.exp,
    "logit": lambda eta: expit(eta) * (1 - expit(eta)),
}


def msm_truth(
    spec: PointLaw, link: str, rows: Population | None = None, nodes: int = NODES
) -> np.ndarray:
    """The working-model coefficients on :math:`(1, a, W_1, a W_1)`, :math:`h = 1`, both arms."""
    rows = _rows(spec, rows)
    w1, w = _w1_rule(rows.law, nodes)
    designs = {
        a: np.column_stack([np.ones_like(w1), np.full_like(w1, a), w1, a * w1]) for a in (0.0, 1.0)
    }
    targets = {a: arm_means_given_w1(spec, a, w1, rows) for a in (0.0, 1.0)}
    beta = np.zeros(4)
    if link == "log":
        beta[0] = np.log(np.sum(w * targets[0.0]))
    elif link == "logit":
        beta[0] = float(logit(np.sum(w * targets[0.0])))
    for _ in range(100):
        score = np.zeros(4)
        information = np.zeros((4, 4))
        for a in (0.0, 1.0):
            eta = designs[a] @ beta
            score += designs[a].T @ (w * (targets[a] - _INVERSE[link](eta)))
            information += designs[a].T @ (designs[a] * (w * _DERIVATIVE[link](eta))[:, None])
        step = np.linalg.solve(information, score)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-14:
            break
    return beta


def projection_truth(
    spec: PointLaw, scale: str, rows: Population | None = None, nodes: int = NODES
) -> np.ndarray:
    """The projection on :math:`(1, W_1)` of the conditional effect (``"difference"``) or the
    log-CRR (``"log_ratio"``), as ``cleverly.effect_modification`` defines them."""
    rows = _rows(spec, rows)
    w1, w = _w1_rule(rows.law, nodes)
    phi = np.column_stack([np.ones_like(w1), w1])
    q0, q1 = arm_means_given_w1(spec, 0.0, w1, rows), arm_means_given_w1(spec, 1.0, w1, rows)
    if scale == "difference":
        return np.linalg.solve(phi.T @ (phi * w[:, None]), phi.T @ (w * (q1 - q0)))
    beta = np.array([np.log(np.sum(w * q1) / np.sum(w * q0)), 0.0])
    for _ in range(100):
        p = expit(phi @ beta)
        score = phi.T @ (w * ((q1 + q0) * p - q1))
        information = phi.T @ (phi * (w * (q1 + q0) * p * (1 - p))[:, None])
        step = np.linalg.solve(information, score)
        beta = beta - step
        if np.max(np.abs(step)) < 1e-14:
            break
    return beta


# --------------------------------------------------------------------------- three arms, doses


def three_arm_truth(spec: PointLaw, nodes: int = NODES) -> dict[float, float]:
    """The row-weighted arm means of a three-arm law."""
    return {arm: arm_mean(spec, arm, nodes=nodes) for arm in spec.arms}


def three_arm_shares(spec: PointLaw, draws: int = 400_000, seed: int = 0) -> np.ndarray:
    """The population arm shares (Monte Carlo; the design test reads them against [0.2, 0.5])."""
    rng = np.random.default_rng(seed)
    return np.asarray(propensities(spec, rng.normal(size=(draws, 3))).mean(axis=0))


#: The outer rule's nodes per axis for the dose laws (300 against 400 agree to 1e-9).
SHIFT_NODES: Final[int] = 300


@functools.cache
def shift_truth(spec: PointLaw, delta: float, nodes: int = SHIFT_NODES) -> float:
    r"""The row-weighted mean under the shift :math:`A + \delta` on a dose law.

    Given :math:`(V, u)` the shifted logit is linear in :math:`(W_1, W_2, \varepsilon)`, so it
    is normal; a tensor Gauss-Legendre rule integrates :math:`(V, u)`.
    """
    z, w = _legendre(nodes, -HALF_WIDTH, HALF_WIDTH)
    v, u = z[:, None], z[None, :]
    weight = w[:, None] * w[None, :]
    rows = population(spec)
    sizes, size_p = rows.sizes, rows.weights
    delta_size, _ = spec.size_terms
    total = 0.0
    for n, p in zip(sizes, size_p, strict=True):
        # dose = m(W, V) + eps + delta, m = 0.3 W1 + 0.6 W2 + 0.8 V
        dose_coef = DOSE_MAIN + DOSE_BY_V * v + spec.dose_latent * u / DOSE_SD
        center = (
            INTERCEPT
            + delta_size * float(laws.size_score(np.array(n)))
            + spec.outcome[2] * v
            + spec.latent * u
            + dose_coef * (DOSE_MEAN[2] * v + delta)
        )
        b1 = spec.outcome[0] + dose_coef * DOSE_MEAN[0]
        b2 = spec.outcome[1] + dose_coef * DOSE_MEAN[1]
        scale = np.sqrt(b1**2 + b2**2 + dose_coef**2)
        inner = logistic_normal(center, scale)
        total += p * float(np.sum(weight * inner))
    return total


# ----------------------------------------------------------------------------------- strata


def stratum_truth(
    spec: PointLaw, level: str, stratum: float, nodes: int = NODES
) -> dict[str, float]:
    """:func:`binary_truth` within one stratum of ``S_row`` (``"row"``) or ``S_cluster``."""
    return binary_truth(spec, population(spec, level, stratum), nodes)
