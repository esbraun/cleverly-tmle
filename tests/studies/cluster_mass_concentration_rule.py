"""The effective-count rule recomputed from an influence curve, and the G4 mutations.

:mod:`tests.studies.cluster_mass_concentration` reads the library's own label, variance and
interval for every gate except G4. G4 asks whether the study can see each component of the rule
fail, so it needs the rule with one component swapped. This module recomputes the components of
one estimate from its influence curve and design, independently of
:mod:`cleverly.inference.cluster`, and reads the rule and each mutation from them. The algebra is
development study D2's (plans repository, ``rows/X151/fixes/F1/d2/family.py`` and ``rules.py``;
``screen/cand3.py`` for :func:`gstar`, :func:`satt` and :func:`icc`), cut to the components the
lead and the mutations read.

**Components** of a curve :math:`\\phi` over clusters :math:`g = 1..J` with weights :math:`w`,
centring mass shares :math:`s_g` and re-centred cluster sums
:math:`S_g = \\sum_{i \\in g}\\phi_i - s_g\\sum_i\\phi_i`:

- ``v0`` :math:`= \\frac{J}{J-1}\\sum_g S_g^2/n^2` (the pre-fix variance) and ``v3``
  :math:`= \\frac{J-1}{J}\\sum_g (S_g/(1-s_g))^2/n^2` (the shipped one).
- ``k0`` :math:`= (\\sum q_g)^2/\\sum q_g^2` with :math:`q_g = \\sum_{i\\in g} w_i^2`; ``karm``
  :math:`= \\min(k_0, \\text{arm Kish})` with the Bernoulli-debiased arm Kish of each arm;
  ``kt`` is ``karm`` where the chi-square of the tested arm's share over clusters of two or more
  rows rejects at 0.001 (or fewer than two such clusters exist), else ``k0``; ``kmass`` reads
  :math:`m_g = \\sum_{i\\in g} w_i` for :math:`q_g`; ``raw`` is :math:`J`.
- ``kr`` :math:`= K_{\\rho,IK} = ` Satterthwaite's df of ``v3`` under the random-effects working
  model :math:`q_g + \\rho(m_g^2 - q_g)`, plus 1, with :math:`\\rho` the curve's one-way ANOVA ICC.
- ``I`` the dominance inflation, and ``pw`` the p-value of the within-cluster test ``Tw``.

**The lead** (:func:`lead`): withheld where ``kt`` < 3; ``supported`` where
:math:`\\lfloor k_t + 0.5\\rfloor` reaches the floor and ``I`` <= 1.07; df count
:math:`k_{df} = \\min(k_t, k_r)` where ``Tw`` rejects at 0.001, else ``kt``; reference
:math:`t(\\max(k_{df} - 2, 1))` when either count rounds below 40, else normal.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Final

import numpy as np
from scipy import stats

TMIN: Final[int] = 3
TREF: Final[int] = 40
I_MAX: Final[float] = 1.07
TEST_LEVEL: Final[float] = 0.001
TW_LEVEL: Final[float] = 0.001
JK1_FLOOR: Final[int] = 10
WITHHELD, PLUGIN, SUPPORTED = 0, 1, 2
Z975: Final[float] = float(stats.norm.ppf(0.975))
#: The per-replicate component columns :func:`components` returns and the driver stores.
COLUMNS: Final[tuple[str, ...]] = (
    "v0", "v3", "k0", "kt", "karm", "kmass", "kr", "raw", "I", "pw", "kt_branch",
)  # fmt: skip


def gstar(g: np.ndarray) -> float:
    """Kish's count of positive cluster masses ``g``."""
    g = g[g > 0]
    return float(g.sum() ** 2 / (g**2).sum())


def satt(v: np.ndarray, s: np.ndarray, a: np.ndarray) -> float:
    """Satterthwaite's df of :math:`\\sum_g a_g (S_g)^2` with re-centred sums of variance ``v``."""
    big = v.sum()
    cgg = -2 * s * v + big * s * s
    e = np.sum(a * (v + cgg))
    sav, sas2, sav2 = np.sum(a * s * v), np.sum(a * s * s), np.sum(a * v * v)
    f = (
        np.sum(a * a * (v * v + 2 * v * cgg))
        + 2 * sav2 * sas2
        + big * big * sas2**2
        + 2 * sav**2
        - 4 * big * sav * sas2
    )
    return float(e * e / f)


def icc(ic: np.ndarray, cl: np.ndarray, m: np.ndarray) -> float:
    """One-way ANOVA intra-cluster correlation of ``ic``, truncated at 0."""
    J = m.size
    n = m.sum()
    if J < 2 or n - J < 1:
        return 0.0
    tot = np.bincount(cl, ic, minlength=J)
    grand = ic.mean()
    msb = np.sum(m * (tot / m - grand) ** 2) / (J - 1)
    msw = (np.sum(ic**2) - np.sum(tot**2 / m)) / (n - J)
    n0 = (n - np.sum(m**2) / n) / (J - 1)
    den = msb + (n0 - 1) * msw
    return float(max(0.0, (msb - msw) / den)) if den > 0 else 0.0


def _arm_kish(arm: np.ndarray, w: np.ndarray, cl: np.ndarray, m: np.ndarray, J: int) -> float:
    na = np.bincount(cl, w * arm, minlength=J)
    cnt = np.bincount(cl, arm.astype(float), minlength=J)
    corr = (
        np.where(m > 1, cnt * (m - cnt) / np.maximum(m - 1, 1), 0.0)
        * (na / np.maximum(cnt, 1)) ** 2
    )
    sq = na**2 - corr
    return float(na.sum() ** 2 / sq.sum()) if sq.sum() > 0 else math.inf


def _chi2_rejects(arm: np.ndarray, cl: np.ndarray, m: np.ndarray, J: int) -> bool:
    multi = m >= 2
    if multi.sum() < 2:
        return True
    n1 = np.bincount(cl, arm.astype(float), minlength=J)[multi]
    mm = m[multi].astype(float)
    p = n1.sum() / mm.sum()
    if not 0 < p < 1:
        return False
    chi = np.sum((n1 - mm * p) ** 2 / (mm * p * (1 - p)))
    return bool(stats.chi2.sf(chi, multi.sum() - 1) < TEST_LEVEL)


def within_p(S: np.ndarray, Q: np.ndarray, s: np.ndarray, m: np.ndarray) -> float:
    """``Tw``'s p-value: :math:`\\sum S_g^2` over clusters of two or more rows against
    :math:`\\sum e_g\\chi^2_1`, :math:`e_g = Q_g(1 - 2s_g) + s_g^2\\sum_h Q_h`, by Satterthwaite."""
    multi = m >= 2
    e = (Q * (1 - 2 * s) + s * s * Q.sum())[multi]
    if not multi.any() or e.sum() <= 0:
        return 1.0
    c = float(np.sum(e**2) / e.sum())
    nu = float(e.sum() ** 2 / np.sum(e**2))
    return float(stats.chi2.sf(float(np.sum(S[multi] ** 2)) / c, nu))


def components(
    ic: np.ndarray,
    cl: np.ndarray,
    w: np.ndarray,
    centring: np.ndarray,
    arms: list[np.ndarray],
    tests: list[np.ndarray],
) -> dict[str, float]:
    """The :data:`COLUMNS` of one estimate's curve ``ic`` on clusters ``cl`` (codes 0..J-1)."""
    ic = np.asarray(ic, float)
    n = ic.size
    J = int(cl.max()) + 1
    m = np.bincount(cl, minlength=J)
    mass = np.bincount(cl, w, minlength=J)
    cm = np.bincount(cl, centring, minlength=J)
    s = cm / cm.sum()
    tot = np.bincount(cl, ic, minlength=J)
    S = tot - s * tot.sum()
    q = np.bincount(cl, w * w, minlength=J)
    tq = q / q.sum()
    Q = np.bincount(cl, ic * ic, minlength=J)
    lev_ok = bool(np.all(s < 1 - 1e-12))
    one_s = np.where(s < 1 - 1e-12, 1 - s, np.nan)
    kish = min((_arm_kish(a, w, cl, m, J) for a in arms), default=math.inf)
    rej = any(_chi2_rejects(a, cl, m, J) for a in tests)
    k0 = gstar(q)
    rho = icc(ic, cl, m.astype(float))
    aw = (J - 1) / J / one_s**2
    kr = satt(q + rho * (mass**2 - q), s, aw) + 1 if lev_ok else math.nan
    infl = (
        math.sqrt((J - 1) / J * np.sum((tq * (1 - 2 * s) + s * s) / one_s**2))
        if lev_ok
        else math.inf
    )
    return {
        "v0": float(J / (J - 1) * np.sum(S**2) / n**2),
        "v3": float((J - 1) / J * np.sum((S / one_s) ** 2) / n**2),
        "k0": k0,
        "kt": min(k0, kish) if rej else k0,
        "karm": min(k0, kish),
        "kmass": gstar(mass),
        "kr": kr,
        "raw": float(J),
        "I": infl,
        "pw": within_p(S, Q, s, m),
        "kt_branch": float((2 if int(np.sum(m >= 2)) < 2 else 1) if rej else 0),
    }


# ------------------------------------------------------------------ the rule, vectorised
def crit(df: np.ndarray) -> np.ndarray:
    """97.5% quantile of ``t(df)``; the normal where ``df`` is infinite; NaN otherwise."""
    df = np.asarray(df, float)
    out = np.full(df.shape, np.nan)
    out[np.isinf(df)] = Z975
    fin = np.isfinite(df) & (df > 1e-9)
    out[fin] = stats.t.ppf(0.975, df[fin])
    return out


def rd(k: np.ndarray) -> np.ndarray:
    """:math:`\\lfloor k + 0.5\\rfloor`, NaN kept."""
    return np.floor(np.asarray(k, float) + 0.5)


Readout = tuple[np.ndarray, np.ndarray, np.ndarray]


def _finish(d: dict[str, Any], kl: Any, v: Any, cond: Any, df: Any, withheld: Any) -> Readout:
    """(label, df, half-width) per replicate."""
    if d["jk1"]:
        lab = np.where((rd(kl) >= JK1_FLOOR) & cond, SUPPORTED, PLUGIN).astype(np.int8)
        return lab, d["lib_df"], crit(d["lib_df"]) * d["lib_se"]
    se = np.sqrt(np.where(np.isfinite(v) & (v >= 0), v, np.nan))
    withheld = withheld | ~np.isfinite(se) | ~np.isfinite(kl)
    sup = ~withheld & (rd(kl) >= d["floor"]) & cond
    lab = np.where(withheld, WITHHELD, np.where(sup, SUPPORTED, PLUGIN)).astype(np.int8)
    return lab, df, np.where(withheld, np.nan, crit(df) * se)


def lead(
    d: dict[str, Any],
    *,
    kl: Any = None,
    kdf: Any = None,
    v: Any = None,
    cond: Any = None,
    df: Any = None,
) -> Readout:
    """The lead, with any one component swapped (the mutations pass the swap)."""
    tw = d["pw"] < TW_LEVEL
    kl = d["kt"] if kl is None else kl
    kdf = np.where(tw, np.minimum(kl, d["kr"]), kl) if kdf is None else kdf
    v = d["v3"] if v is None else v
    cond = (d["I"] <= I_MAX) if cond is None else cond
    dfv = np.maximum(kdf - 2, 1.0) if df is None else df
    dfv = np.where((rd(kl) < TREF) | (rd(kdf) < TREF), dfv, np.inf)
    return _finish(d, kl, v, cond, dfv, ~(kl >= TMIN))


def today(d: dict[str, Any]) -> Readout:
    """The pre-fix rule: ``V0`` on raw ``J``, ``t(J - 2)`` below 40, no condition."""
    k = d["raw"]
    df = np.where(rd(k) < TREF, k - 2, np.inf)
    return _finish(d, k, d["v0"], np.ones(k.shape, bool), df, ~(rd(k) >= TMIN))


def _m_raw(d: dict[str, Any]) -> Readout:
    return lead(d, kl=d["raw"])


def _m_k0(d: dict[str, Any]) -> Readout:
    return lead(d, kl=d["k0"])


def _m_v0(d: dict[str, Any]) -> Readout:
    return lead(d, v=d["v0"])


def _m_nogate(d: dict[str, Any]) -> Readout:
    return lead(d, kdf=d["kt"])


def _m_rho1(d: dict[str, Any]) -> Readout:
    tw = d["pw"] < TW_LEVEL
    kt, kr = d["kt"], d["kr"]
    kdf = np.where(tw, np.minimum(kt, kr), kt)
    df = np.where(tw, np.maximum(np.minimum(kt - 2, kr - 1), 1.0), np.maximum(kt - 2, 1.0))
    return lead(d, kdf=kdf, df=df)


def _m_f3(d: dict[str, Any]) -> Readout:
    kf = np.where(d["pw"] < TW_LEVEL, np.minimum(d["kt"], d["kr"]), d["kt"])
    df = np.where(rd(kf) < TREF, kf - 2, np.inf)
    return _finish(d, kf, d["v3"], d["I"] <= I_MAX, df, ~(kf >= TMIN))


def _m_cond(d: dict[str, Any]) -> Readout:
    return lead(d, cond=np.ones(d["kt"].shape, bool))


def _m_sumw(d: dict[str, Any]) -> Readout:
    kl = np.where(d["kt_branch"] > 0, np.minimum(d["kmass"], d["karm"]), d["kmass"])
    return lead(d, kl=kl)


#: (name, mutation, witnesses, counted clauses). A mutation fires when any witness fires on a
#: counted clause; ``()`` counts none (a unit witness, reported only). The clauses are
#: ``coverage`` (99% lower end below 0.92 or upper end below 0.935), ``narrow`` (SE-ratio lower
#: end below 0.93) and ``wide`` (SE-ratio lower end above 1.07, or upper end above 1.07 with no
#: passing reading).
MUTATIONS: Final[tuple[tuple[str, Callable[[dict[str, Any]], Readout], tuple[tuple[str, str], ...], tuple[str, ...]], ...]] = (
    ("raw J for K", _m_raw, (("ctk4_equal40", "ate"),), ("coverage",)),
    ("total for arm mass", _m_k0, (("ctk4_equal40", "ate"),), ("coverage",)),
    ("V0 for V3", _m_v0, (("re+_fewlarge", "ate"),), ("coverage", "narrow", "wide")),
    ("df gate removed", _m_nogate, (("re+_fewlarge", "ate"),), ("coverage", "narrow", "wide")),
    (
        "Krho_ik - 1 for Krho_ik - 2",
        _m_rho1,
        (("ltmle_re+_ltmle5", "ate_regimen[always vs never]"),),
        ("coverage",),
    ),
    ("label reads Tw", _m_f3, (("re_lnorm1_J30", "ey1"), ("re_lnorm1_J30", "ey0")), ("coverage", "narrow")),
    ("no condition", _m_cond, (("ltmle_iid_giant0.5", "ate_regimen[always vs never]"),), ("wide",)),
    ("sum w for sum w^2", _m_sumw, (("iid_w10_equal100", "ate"),), ()),
)  # fmt: skip
