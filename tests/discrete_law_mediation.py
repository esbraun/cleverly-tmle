r"""A finite law over ``(W, A, Z, M, Y)`` that a finite sample realises exactly.

The mediation functionals of Díaz, Hejazi, Rudolph and van der Laan (2021, arXiv:1912.09936v2,
section 2) read five nuisances and two pseudo-regressions, and their efficient influence
function, its second-order remainder and its robustness table are claims that no simulation
can settle to machine precision.  This module supplies a law on which they are settled by
enumeration.

The support is ``(w, a, z, m, y)``: ``W`` at eight levels, ``A`` binary (or three arms in
:func:`three_arm`), ``Z`` binary (or absent in :func:`no_z`), ``M = (M1, M2)`` with ``M1``
binary and ``M2`` at three levels, coded ``m = 3 M1 + M2``, and ``Y`` binary.  Every factor of

.. math::

    p(w, a, z, m_1, m_2, y) = p(w)\, g(a \mid w)\, q(z \mid a, w)\,
        p(m_1 \mid a, z, w)\, p(m_2 \mid a, z, m_1, w)\, p(y \mid a, z, m, w)

is drawn from a grid of quarters (``p(w)`` from sixteenths), so each cell probability is a
multiple of ``1 / N`` with ``N = 16384`` and :meth:`MediationLaw.frame` *is* the law.  The draw
is seeded, and ``Z`` acts on ``M`` and ``Y`` and ``A`` on all three, so no product of errors
vanishes by symmetry.  The variant :func:`iie_null` removes ``A`` from ``Z``, ``M1`` and
``M2``, so ``p(m | a, w) = p(m | w)`` and the indirect effect is zero.

Everything here is written longhand from the identification formula and shares no code with
the library: the functionals (:func:`theta`, :func:`theta_ipsi`), the efficient influence
function in its general form (terms (5)-(7) of the paper) and its binary-``Z`` form (12)-(14)
(:func:`eif`), the second-order remainder in its corrected closed form and in the typeset form
of the supplement's Theorem 4 (:func:`remainder`), and the population TMLE of section 4.2
(:func:`tmle_limit`).  The functionals stay analytic in the cell probabilities, so
:func:`gateaux` differentiates them by a complex step.

Mutation hooks.  :func:`eif` takes ``mutation=`` with ``"drop_z_term"`` (M1, term (13)
dropped), ``"drop_qr"`` (M2, the ``q / r`` factor of the clever covariate dropped) and
``"drop_h"`` (M3, its ``h`` factors dropped).  :func:`tmle_limit` and :func:`one_step_limit`
take ``u_style="lemma1"`` (M19, the c-weighted regression of the supplement's Lemma 1 in place
of the plan's counterfactual regression).

The incremental blocks of Hejazi et al. (2023) have the same tools: :func:`ipsi_pseudo` (the
pseudo-regressions :math:`\bar u`, :math:`\Delta v`, :math:`\Delta s` and :math:`q_2`),
:func:`ipsi_eif`, :func:`ipsi_gateaux`, :func:`ipsi_one_step_limit` and the population
targeting loop :func:`ipsi_tmle` of plan X5 2.3 (IPSI), whose ``mutation=`` takes
``"no_g_tilt"`` (M12), ``"s4_g"`` (M13, the supplement's typeset ``g`` covariates),
``"no_u_intercept"`` (M14) and ``"u_initial"`` (M18, the :math:`\bar u` tilt on the initial
:math:`\hat u`).
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

#: Rows in the realised sample.  Every cell probability is a multiple of ``1 / N``.
N = 16384

#: Levels of ``W``.
N_W = 8

#: Levels of ``M = (M1, M2)``, coded ``m = 3 * M1 + M2``.
N_M = 6

#: ``N * P(W = w)``: sixteenths, every level present.
_W_COUNTS = np.array([3, 1, 2, 2, 1, 3, 2, 2])

#: The seed of the default draw.
SEED = 20261129

#: The building blocks ``(a', a*)`` of the static effects, in report order.
BLOCKS: tuple[tuple[int, int], ...] = ((1, 1), (1, 0), (0, 0))

_QUARTERS = (0.25, 0.5, 0.75)
_THIRDS = ((0.25, 0.25, 0.5), (0.25, 0.5, 0.25), (0.5, 0.25, 0.25))


def _expit(x: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: Any) -> Any:
    return np.log(p / (1.0 - p))


@dataclass(frozen=True)
class MediationLaw:
    """The joint law ``P[w, a, z, m, y]`` and its sample.

    Parameters
    ----------
    probs : ndarray
        ``(N_W, K, N_Z, N_M, 2)`` cell probabilities, multiples of ``1 / N``.  ``N_Z`` is one
        on a law without ``Z``.
    """

    probs: np.ndarray
    support: tuple[tuple[int, int, int, int, int], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        shape = self.probs.shape
        object.__setattr__(
            self, "support", tuple(itertools.product(*(range(size) for size in shape)))
        )

    @property
    def arms(self) -> int:
        """``K``, the treatment levels."""
        return int(self.probs.shape[1])

    @property
    def has_z(self) -> bool:
        """Whether ``Z`` is part of the law."""
        return bool(self.probs.shape[2] == 2)

    @property
    def counts(self) -> np.ndarray:
        """``N * probs``, integral by construction."""
        counts = self.probs * N
        rounded = np.rint(counts)
        assert np.max(np.abs(counts - rounded)) < 1e-6
        return rounded.astype(int)

    def frame(self) -> pd.DataFrame:
        """The ``N``-row sample whose empirical law is exactly :attr:`probs`.

        Columns ``W``, ``A``, ``Z`` (on a law with ``Z``), ``M1``, ``M2`` and ``Y``.  Rows are
        laid out in :attr:`support` order, one block per support point.
        """
        counts = [self.counts[cell] for cell in self.support]
        cells = np.repeat(np.arange(len(self.support)), counts)
        values = np.array(self.support, dtype=float)[cells]
        out = {"W": values[:, 0], "A": values[:, 1]}
        if self.has_z:
            out["Z"] = values[:, 2]
        out["M1"] = np.floor(values[:, 3] / 3.0)
        out["M2"] = values[:, 3] - 3.0 * out["M1"]
        out["Y"] = values[:, 4]
        return pd.DataFrame(out)

    def nuisances(self) -> dict[str, np.ndarray]:
        """The true nuisance tables of :func:`tables`."""
        return tables(self.probs)


def tables(probs: Any) -> dict[str, Any]:
    """The nuisances of a law, as tables over its support.

    Returns
    -------
    dict
        ``g[w, a]``, ``q[w, a, z]`` (``P(Z = z | a, w)``), ``pm[w, a, z, m]``
        (``p(m | a, z, w)``), ``pma[w, a, m]`` (``p(m | a, w)``), ``b[w, a, z, m]``
        (``E(Y | a, z, m, w)``), ``h[w, m, a]`` (``P(A = a | m, w)``), ``r[w, a, m, z]``
        (``P(Z = z | a, m, w)``) and ``pw[w]``.
    """
    p = np.asarray(probs)
    pw = p.sum(axis=(1, 2, 3, 4))
    pwa = p.sum(axis=(2, 3, 4))
    pwaz = p.sum(axis=(3, 4))
    pwazm = p.sum(axis=4)
    pwam = pwazm.sum(axis=2)
    pwm = pwam.sum(axis=1)
    return {
        "pw": pw,
        "g": pwa / pw[:, None],
        "q": pwaz / pwa[:, :, None],
        "pm": pwazm / pwaz[:, :, :, None],
        "pma": pwam / pwa[:, :, None],
        "b": p[..., 1] / pwazm,
        "h": np.transpose(pwam / pwm[:, None, :], (0, 2, 1)),
        "r": np.transpose(pwazm / pwam[:, :, None, :], (0, 1, 3, 2)),
    }


def draw(
    seed: int = SEED, *, arms: int = 2, has_z: bool = True, iie_null: bool = False
) -> MediationLaw:
    """Draw a law whose every cell probability is a multiple of ``1 / N``.

    Parameters
    ----------
    seed : int
        The seed of the quarter-grid draw.
    arms : int
        Treatment levels: 2, or 3 for :func:`three_arm`.
    has_z : bool
        Whether ``Z`` is part of the law.
    iie_null : bool
        Remove ``A`` from ``Z``, ``M1`` and ``M2``, so ``p(m | a, w) = p(m | w)``.

    Returns
    -------
    MediationLaw
        The law.
    """
    rng = np.random.default_rng(seed)
    n_z = 2 if has_z else 1
    pw = _W_COUNTS / 16.0
    if arms == 2:
        g1 = rng.choice(_QUARTERS, size=N_W)
        g = np.column_stack([1.0 - g1, g1])
    else:
        assert arms == 3
        g = np.array([_THIRDS[i] for i in rng.integers(0, 3, size=N_W)])
    a_axis = 1 if iie_null else arms
    q1 = rng.choice(_QUARTERS, size=(N_W, a_axis))
    pm1 = rng.choice(_QUARTERS, size=(N_W, a_axis, n_z))
    pm2 = np.array(_THIRDS)[rng.integers(0, 3, size=(N_W, a_axis, n_z, 2))]
    py = rng.choice(_QUARTERS, size=(N_W, arms, n_z, N_M))
    probs = np.zeros((N_W, arms, n_z, N_M, 2))
    for w, a, z, m, y in itertools.product(
        range(N_W), range(arms), range(n_z), range(N_M), range(2)
    ):
        k = 0 if iie_null else a
        level = 1.0 if not has_z else (q1[w, k] if z == 1 else 1.0 - q1[w, k])
        m1, m2 = divmod(m, 3)
        first = pm1[w, k, z] if m1 == 1 else 1.0 - pm1[w, k, z]
        second = pm2[w, k, z, m1, m2]
        outcome = py[w, a, z, m] if y == 1 else 1.0 - py[w, a, z, m]
        probs[w, a, z, m, y] = pw[w] * g[w, a] * level * first * second * outcome
    return MediationLaw(probs)


def three_arm(seed: int = SEED) -> MediationLaw:
    """The law with a three-level treatment."""
    return draw(seed, arms=3)


def no_z(seed: int = SEED) -> MediationLaw:
    """The law without ``Z``, on which the static functional is the natural one."""
    return draw(seed, has_z=False)


def iie_null(seed: int = SEED) -> MediationLaw:
    """The law with ``p(m | a, w) = p(m | w)``, on which ``iie = 0``."""
    return draw(seed, iie_null=True)


# --------------------------------------------------------------------------- functionals


def theta(probs: Any, treated: int, control: int) -> Any:
    r"""The building block :math:`\theta(a', a^*)`, enumerated.

    .. math::

        \theta(a', a^*) = \sum_w p(w) \sum_z \sum_m b(a', z, m, w)\, q(z \mid a', w)\,
            p(m \mid a^*, w)

    Analytic in ``probs``: divisions and sums only.
    """
    t = tables(probs)
    inner = np.einsum("wzm,wz,wm->w", t["b"][:, treated], t["q"][:, treated], t["pma"][:, control])
    return (t["pw"] * inner).sum()


def no_z_formula(probs: Any, treated: int, control: int) -> Any:
    r"""The mediation formula with ``Z`` marginalised: :math:`E_W \int E(Y \mid a', m, W)
    p(m \mid a^*, W)\, dm`.

    What a fit that drops ``Z`` from the data computes, and the natural-effect formula when
    there is no ``Z``.  On a law with ``Z`` it differs from :func:`theta` (mutation M17).
    """
    collapsed = np.asarray(probs).sum(axis=2, keepdims=True)
    return theta(collapsed, treated, control)


def theta_ipsi(probs: Any, delta: float, which: int) -> Any:
    r"""The incremental building blocks of Hejazi et al. (2023, Theorem 3.1), binary ``A``.

    ``which=1`` is :math:`\theta_{1,\delta} = E_W \sum_a g_\delta(a \mid W) \sum_z \int b\, q\,
    p(m \mid a, W)`; ``which=2`` is :math:`\theta_{2,\delta}`, with ``M`` drawn from
    :math:`p(m \mid W)`.  ``delta = 1, which = 1`` is :math:`\theta_{1,0}`.
    """
    t = tables(probs)
    p = np.asarray(probs)
    pmw = p.sum(axis=(1, 2, 4)) / t["pw"][:, None]
    g1 = t["g"][:, 1]
    gd1 = delta * g1 / (delta * g1 + 1.0 - g1)
    gd = [1.0 - gd1, gd1]
    total = 0.0
    for a in (0, 1):
        pm = t["pma"][:, a] if which == 1 else pmw
        total = total + gd[a] * np.einsum("wzm,wz,wm->w", t["b"][:, a], t["q"][:, a], pm)
    return (t["pw"] * total).sum()


def mean_outcome(probs: Any) -> Any:
    """``E[Y]``."""
    return np.asarray(probs)[..., 1].sum()


def truth(law: MediationLaw, blocks: Sequence[tuple[int, int]] = BLOCKS) -> np.ndarray:
    """:func:`theta` at each block."""
    return np.array([float(theta(law.probs, *block)) for block in blocks])


def gateaux(law: MediationLaw, treated: int, control: int, *, step: float = 1e-30) -> np.ndarray:
    r"""The Gateaux derivative of :func:`theta` at every support point, by complex step.

    :math:`D(o) = \frac{d}{dt} \Psi((1 - t) P + t \delta_o)` at ``t = 0``, the efficient
    influence function of the nonparametric model, from :func:`theta` alone.  The result has
    the shape of :attr:`MediationLaw.probs`.
    """
    base = law.probs.astype(complex)
    out = np.zeros(law.probs.shape)
    for cell in law.support:
        mass = np.zeros_like(base)
        mass[cell] = 1.0
        out[cell] = np.imag(theta((1.0 - 1j * step) * base + 1j * step * mass, treated, control))
    return out / step


def path_derivative(
    law: MediationLaw, treated: int, control: int, score: np.ndarray, *, step: float = 1e-30
) -> float:
    """``d/dt theta(P (1 + t s))`` at ``t = 0`` for a mean-zero score ``s``, by complex step."""
    perturbed = law.probs * (1.0 + 1j * step * score)
    return float(np.imag(theta(perturbed, treated, control)) / step)


# --------------------------------------------------------------------------- nuisances


def perturbed(law: MediationLaw, seed: int = 7, spread: float = 0.15) -> dict[str, np.ndarray]:
    """Wrong nuisance tables of the right shapes, each a function of its own arguments only.

    Each table is the truth plus a uniform draw on ``(-spread, spread)``, clipped to
    ``[0.03, 0.97]``.  Two arms only.
    """
    assert law.arms == 2
    rng = np.random.default_rng(seed)
    t = law.nuisances()
    clip = lambda x: np.clip(x, 0.03, 0.97)  # noqa: E731
    g1 = clip(t["g"][:, 1] + rng.uniform(-spread, spread, N_W))
    q1 = clip(t["q"][:, :, -1] + rng.uniform(-spread, spread, (N_W, 2)))
    q = np.stack([1.0 - q1, q1], axis=2) if law.has_z else np.ones((N_W, 2, 1))
    b = clip(t["b"] + rng.uniform(-spread, spread, t["b"].shape))
    h1 = clip(t["h"][:, :, 1] + rng.uniform(-spread, spread, (N_W, N_M)))
    r1 = clip(t["r"][..., -1] + rng.uniform(-spread, spread, (N_W, 2, N_M)))
    r = np.stack([1.0 - r1, r1], axis=3) if law.has_z else np.ones((N_W, 2, N_M, 1))
    return {
        "g": np.column_stack([1.0 - g1, g1]),
        "q": q,
        "b": b,
        "h": np.stack([1.0 - h1, h1], axis=2),
        "r": r,
    }


def mix(
    truth_tables: Mapping[str, np.ndarray], wrong: Mapping[str, np.ndarray], wrong_names: str
) -> dict[str, np.ndarray]:
    """The true tables with the named ones (letters of ``gqhrb``) replaced by the wrong ones."""
    out = {key: np.array(truth_tables[key]) for key in "gqhrb"}
    for name in wrong_names:
        if name in "gqhrb":
            out[name] = np.array(wrong[name])
    return out


def _design(law: MediationLaw, a: Any) -> np.ndarray:
    """The main-effects design ``(1, a, w / (N_W - 1))`` of a wrong pseudo-regression."""
    w = np.arange(N_W, dtype=float) / (N_W - 1)
    a = np.broadcast_to(np.asarray(a, dtype=float), w.shape)
    return np.column_stack([np.ones(N_W), a, w])


def _wls(x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> np.ndarray:
    root = np.sqrt(weight)
    return np.linalg.lstsq(x * root[:, None], y * root, rcond=None)[0]


def _wlogit(x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> np.ndarray:
    beta = np.zeros(x.shape[1])
    for _ in range(200):
        mu = _expit(x @ beta)
        step = np.linalg.solve(
            (x * (weight * mu * (1.0 - mu))[:, None]).T @ x, x.T @ (weight * (y - mu))
        )
        beta = beta + step
        if np.max(np.abs(step)) < 1e-14:
            break
    return beta


def regress(
    law: MediationLaw, target: np.ndarray, at: int, *, wrong: bool, logistic: bool = False
) -> np.ndarray:
    """The pseudo-regression of a ``[w, a, m]`` target on ``(A, W)``, evaluated at ``A = at``.

    ``wrong=False`` is the true conditional mean :math:`\\sum_m f(w, a, m) p(m | a, w)`;
    ``wrong=True`` is the main-effects projection on ``(1, A, W code)`` under the law
    (least squares, or logistic with ``logistic=True``).
    """
    t = law.nuisances()
    means = np.einsum("wam,wam->wa", target, t["pma"])
    if not wrong:
        return np.asarray(means[:, at])
    pwa = law.probs.sum(axis=(2, 3, 4))
    x = np.vstack([_design(law, a) for a in range(law.arms)])
    y = np.concatenate([means[:, a] for a in range(law.arms)])
    weight = np.concatenate([pwa[:, a] for a in range(law.arms)])
    fit = _wlogit(x, y, weight) if logistic else _wls(x, y, weight)
    prediction = _design(law, at) @ fit
    return np.asarray(_expit(prediction) if logistic else prediction)


def _broadcast_m(table: np.ndarray, arms: int) -> np.ndarray:
    """A ``[w, m]`` table as ``[w, a, m]``."""
    return np.broadcast_to(table[:, None, :], (table.shape[0], arms, table.shape[1]))


def pseudo(
    law: MediationLaw,
    nuisance: Mapping[str, np.ndarray],
    block: tuple[int, int],
    *,
    wrong: bool = False,
    u_style: str = "plan",
) -> tuple[np.ndarray, np.ndarray]:
    """The pseudo-regressions ``(du[w], v[w])`` of one block at the given nuisances.

    ``du`` is :math:`\\Delta u(w) = u(1, w) - u(0, w)` with
    :math:`u(z, w) = E[b(a', z, M, W) | A = a^*, W]`, the plan's counterfactual regression,
    or with ``u_style="lemma1"`` the supplement's Lemma 1, :math:`E[b c | Z = z, A = a', W]`
    with ``c`` read from the given (possibly wrong) ``g``, ``q``, ``h`` and ``r``.  ``v`` is
    :math:`v(a^*, w) = E[\\sum_z b(a', z, M, W) q(z | a', W) | A = a^*, W]`.
    """
    treated, control = block
    b, q = nuisance["b"], nuisance["q"]
    if not law.has_z:
        du = np.zeros(N_W)
    elif u_style == "plan":
        diff = b[:, treated, 1] - b[:, treated, 0]
        du = regress(law, _broadcast_m(diff, law.arms), control, wrong=wrong)
    else:
        assert u_style == "lemma1"
        t = law.nuisances()
        g, h, r = nuisance["g"], nuisance["h"], nuisance["r"]
        u = []
        for z in (0, 1):
            c = (
                g[:, treated, None]
                * q[:, treated, z, None]
                * h[:, :, control]
                / (g[:, control, None] * r[:, treated, :, z] * h[:, :, treated])
            )
            u.append(np.einsum("wm,wm->w", b[:, treated, z] * c, t["pm"][:, treated, z]))
        du = u[1] - u[0]
    tilde = np.einsum("wzm,wz->wm", b[:, treated], q[:, treated])
    v = regress(law, _broadcast_m(tilde, law.arms), control, wrong=wrong, logistic=True)
    return du, v


# --------------------------------------------------------------------------- the EIF


def eif(
    law: MediationLaw,
    nuisance: Mapping[str, np.ndarray],
    block: tuple[int, int],
    du: np.ndarray,
    v: np.ndarray,
    center: float,
    *,
    form: str = "binary",
    mutation: str | None = None,
) -> np.ndarray:
    r"""The EIF of :math:`\theta(a', a^*)` at the given nuisances, at every support point.

    ``form="binary"`` is (12)-(14) of the paper,

    .. math::

        D = H_Y \{Y - b(a', Z, M, W)\} + \frac{1\{A = a'\}}{g(a' | W)} \Delta u(W)
            \{Z - q(1 | a', W)\} + \frac{1\{A = a^*\}}{g(a^* | W)} \{\tilde Y - v(a^*, W)\}
            + v(a^*, W) - \theta,

    with :math:`H_Y = 1\{A = a'\} q(Z | a') h(a^* | M) / \{g(a^*) r(Z | a', M) h(a' | M)\}`.
    ``form="general"`` is terms (5)-(7), with the clever covariate
    :math:`c = g(a') q(Z | a') h(a^* | M) / \{g(a^*) r(Z | a', M) h(a' | M)\}` and the
    general ``Z`` term :math:`u(Z) - \sum_z u(z) q(z | a')`.  The result has the shape of
    :attr:`MediationLaw.probs`.

    ``mutation`` breaks one component: ``"drop_z_term"`` drops term (13), ``"drop_qr"`` the
    ``q / r`` factor of :math:`H_Y`, ``"drop_h"`` its ``h`` factors.
    """
    treated, control = block
    g, q, h, r, b = (np.asarray(nuisance[key]) for key in "gqhrb")
    out = np.zeros(law.probs.shape)
    for w, a, z, m, y in law.support:
        g_t, g_c = g[w, treated], g[w, control]
        ratio = q[w, treated, z] / r[w, treated, m, z] if law.has_z else 1.0
        if mutation == "drop_qr":
            ratio = 1.0
        hratio = 1.0 if mutation == "drop_h" else h[w, m, control] / h[w, m, treated]
        residual = y - b[w, treated, z, m]
        tilde = sum(b[w, treated, k, m] * q[w, treated, k] for k in range(q.shape[2]))
        if form == "binary":
            outcome_term = (a == treated) * ratio * hratio / g_c * residual
            z_term = (a == treated) / g_t * du[w] * (z - q[w, treated, -1]) if law.has_z else 0.0
        else:
            c = g_t * ratio * hratio / g_c
            outcome_term = (a == treated) / g_t * c * residual
            # u(z) - sum_z u(z) q(z | a'), with u(0) set to zero: only the difference enters.
            u = (0.0, du[w])
            z_term = (
                (a == treated) / g_t * (u[z] - sum(u[k] * q[w, treated, k] for k in (0, 1)))
                if law.has_z
                else 0.0
            )
        if mutation == "drop_z_term":
            z_term = 0.0
        m_term = (a == control) / g_c * (tilde - v[w])
        out[w, a, z, m, y] = outcome_term + z_term + m_term + v[w] - center
    return out


def one_step_limit(
    law: MediationLaw,
    nuisance: Mapping[str, np.ndarray],
    block: tuple[int, int],
    *,
    wrong_pseudo: bool = False,
    u_style: str = "plan",
    mutation: str | None = None,
) -> float:
    """``P D(eta_1) - theta``: the one-step estimator's limit minus the truth."""
    du, v = pseudo(law, nuisance, block, wrong=wrong_pseudo, u_style=u_style)
    curve = eif(law, nuisance, block, du, v, 0.0, mutation=mutation)
    return float((law.probs * curve).sum() - theta(law.probs, *block))


def _kappa(
    law: MediationLaw,
    tab: Mapping[str, np.ndarray],
    w: int,
    block: tuple[int, int],
    z: int,
    m: int,
) -> float:
    """:math:`\\kappa = q h^* / (r h')` of one table set at one cell."""
    treated, control = block
    ratio = tab["q"][w, treated, z] / tab["r"][w, treated, m, z] if law.has_z else 1.0
    return float(ratio * tab["h"][w, m, control] / tab["h"][w, m, treated])


def remainder(
    law: MediationLaw,
    nuisance: Mapping[str, np.ndarray],
    block: tuple[int, int],
    *,
    wrong_pseudo: bool = False,
    typeset: bool = False,
) -> float:
    r"""The second-order remainder in closed form, corrected or as typeset.

    With :math:`g' = g(a' | W)`, :math:`g^* = g(a^* | W)`, subscript 1 for the limits and
    :math:`\kappa = q h^* / (r h')`, the corrected form is

    .. math::

        R = (v_1 - v)(1 - g^*/g_1^*) + (g'/g_1^*) \int (\kappa_1 - \kappa)(b - b_1)
            q\, p(m | z, a') + (g^*/g_1^*) \int (u - u_1)(q_1 - q)
            + (g'/g_1^*) \int \kappa (b_1 - b)(q_1 - q) p(m | z, a')
            + (g^*/g_1^* - g'/g_1') \int u_1 (q_1 - q),

    averaged over ``W``.  ``typeset=True`` is the supplement's Theorem 4 as printed: the third
    term weighted :math:`g'/g_1^*` and the last term missing.
    """
    treated, control = block
    t = law.nuisances()
    one = {key: np.asarray(nuisance[key]) for key in "gqhrb"}
    du1, v1 = pseudo(law, one, block, wrong=wrong_pseudo)
    du0, v0 = pseudo(law, {key: t[key] for key in "gqhrb"}, block)
    total = np.zeros(N_W)
    for w in range(N_W):
        gt, gc = t["g"][w, treated], t["g"][w, control]
        gt1, gc1 = one["g"][w, treated], one["g"][w, control]
        term = (v1[w] - v0[w]) * (1.0 - gc / gc1)
        zs = range(2) if law.has_z else range(1)
        for z in zs:
            for m in range(N_M):
                density = t["pm"][w, treated, z, m]
                db = t["b"][w, treated, z, m] - one["b"][w, treated, z, m]
                gap = _kappa(law, one, w, block, z, m) - _kappa(law, t, w, block, z, m)
                term += gt / gc1 * gap * db * t["q"][w, treated, z] * density
        if law.has_z:
            dq = one["q"][w, treated, 1] - t["q"][w, treated, 1]
            # u(1) - u(0) is all that enters: (q1 - q) sums to zero over z.
            weight = gt / gc1 if typeset else gc / gc1
            term += weight * (du0[w] - du1[w]) * dq
            inner = 0.0
            for m in range(N_M):
                for z, sign in ((1, 1.0), (0, -1.0)):
                    inner += (
                        sign
                        * _kappa(law, t, w, block, z, m)
                        * (one["b"][w, treated, z, m] - t["b"][w, treated, z, m])
                        * t["pm"][w, treated, z, m]
                    )
            term += gt / gc1 * inner * dq
            if not typeset:
                term += (gc / gc1 - gt / gt1) * du1[w] * dq
        total[w] = term
    return float((t["pw"] * total).sum())


# --------------------------------------------------------------------------- population TMLE


def _solve(offset: np.ndarray, columns: np.ndarray, y: np.ndarray, weight: np.ndarray) -> Any:
    """A logistic tilt with no intercept, solved by Newton with a likelihood backtrack."""
    beta = np.zeros(columns.shape[1])

    def loglik(coef: np.ndarray) -> float:
        eta = offset + columns @ coef
        return float(np.sum(weight * (y * eta - np.logaddexp(0.0, eta))))

    current = loglik(beta)
    for _ in range(200):
        mu = _expit(offset + columns @ beta)
        score = columns.T @ (weight * (y - mu))
        if np.max(np.abs(score)) < 1e-15:
            break
        hessian = (columns * (weight * mu * (1.0 - mu))[:, None]).T @ columns
        step = np.linalg.lstsq(hessian, score, rcond=1e-13)[0]
        size = 1.0
        for _ in range(60):
            candidate = loglik(beta + size * step)
            if candidate >= current - 1e-13 * max(1.0, abs(current)):
                break
            size *= 0.5
        beta = beta + size * step
        current = loglik(beta)
        if np.max(np.abs(size * step)) < 1e-15:
            break
    return beta


def tmle_limit(
    law: MediationLaw,
    nuisance: Mapping[str, np.ndarray],
    blocks: Sequence[tuple[int, int]] = BLOCKS,
    *,
    wrong_pseudo: bool = False,
    u_style: str = "plan",
    submodel: str = "weighted",
) -> np.ndarray:
    """The population TMLE of section 4.2 at the given nuisance limits, minus the truth.

    The tilts run in the order ``q`` then ``b`` then ``v`` on the law's own cell weights, and
    ``u`` regresses the initial ``b`` and is not recomputed after ``b`` moves.  The default
    ``submodel="weighted"`` gives each block its own single-column tilts, with the clever
    covariate's magnitude in the regression weight (plan X5 2.3 steps 3, 4 and 7);
    ``"pooled"`` (M20) solves one multi-column ``q`` tilt and one multi-column ``b`` tilt over
    every block, with the clever covariates as columns and no weight.
    """
    t = law.nuisances()
    g, q, h, r, b = (np.array(nuisance[key], dtype=float) for key in "gqhrb")
    grid = np.array(law.support)
    w, a, z, m, y = (grid[:, k] for k in range(5))
    weight = law.probs.reshape(-1)
    du = [pseudo(law, nuisance, block, wrong=wrong_pseudo, u_style=u_style)[0] for block in blocks]

    def ratio(q_t: np.ndarray, treated: int, zz: Any, mm: Any, ww: Any) -> Any:
        return q_t[ww, treated, zz] / r[ww, treated, mm, zz] if law.has_z else 1.0

    def covariate(
        q_t: np.ndarray, block: tuple[int, int], aa: Any, zz: Any, mm: Any, ww: Any
    ) -> Any:
        treated, control = block
        return (
            (aa == treated)
            * ratio(q_t, treated, zz, mm, ww)
            * h[ww, mm, control]
            / (h[ww, mm, treated] * g[ww, control])
        )

    def with_level(q1: np.ndarray) -> np.ndarray:
        return np.stack([1.0 - q1, q1], axis=2)

    tilted: list[tuple[np.ndarray, np.ndarray]] = []
    if submodel == "pooled":
        q_t = q.copy()
        if law.has_z:
            cz = np.zeros((N_W, law.arms, len(blocks)))
            for k, (treated, _) in enumerate(blocks):
                cz[:, treated, k] = du[k] / g[:, treated]
            eps = _solve(_logit(q[w, a, 1]), cz[w, a], z.astype(float), weight)
            q_t = with_level(_expit(_logit(q[:, :, 1]) + cz @ eps))
        columns = np.column_stack([covariate(q_t, block, a, z, m, w) for block in blocks])
        beta = _solve(_logit(b[w, a, z, m]), columns, y.astype(float), weight)
        cells = np.array(
            list(itertools.product(range(N_W), range(law.arms), range(b.shape[2]), range(N_M)))
        )
        ww, aa, zz, mm = (cells[:, k] for k in range(4))
        shift = np.column_stack([covariate(q_t, block, aa, zz, mm, ww) for block in blocks])
        b_t = _expit(_logit(b) + (shift @ beta).reshape(b.shape))
        tilted = [(q_t, b_t)] * len(blocks)
    else:
        for k, (treated, control) in enumerate(blocks):
            q_t = q.copy()
            if law.has_z:
                sign = np.sign(du[k])
                column = ((a == treated) * sign[w]).astype(float)
                cell_weight = weight * (a == treated) * np.abs(du[k][w]) / g[w, treated]
                if np.any(cell_weight * column):
                    eps = _solve(_logit(q[w, a, 1]), column[:, None], z.astype(float), cell_weight)
                    q1 = q[:, :, 1].copy()
                    q1[:, treated] = _expit(_logit(q1[:, treated]) + eps[0] * sign)
                    q_t = with_level(q1)
            hy = covariate(q_t, (treated, control), a, z, m, w)
            column = (a == treated).astype(float)[:, None]
            beta = _solve(_logit(b[w, a, z, m]), column, y.astype(float), weight * hy)
            b_t = b.copy()
            b_t[:, treated] = _expit(_logit(b[:, treated]) + beta[0])
            tilted.append((q_t, b_t))
    out = []
    for (treated, control), (q_t, b_t) in zip(blocks, tilted, strict=True):
        tilde = np.einsum("wzm,wz->wm", b_t[:, treated], q_t[:, treated])
        v = np.column_stack(
            [
                regress(law, _broadcast_m(tilde, law.arms), arm, wrong=wrong_pseudo, logistic=True)
                for arm in range(law.arms)
            ]
        )
        if submodel == "pooled":
            column = ((a == control) / g[w, control])[:, None]
            e = _solve(_logit(v[w, a]), column, tilde[w, m], weight)[0]
            v_t = _expit(_logit(v[:, control]) + e / g[:, control])
        else:
            column = (a == control).astype(float)[:, None]
            e = _solve(_logit(v[w, a]), column, tilde[w, m], weight / g[w, control])[0]
            v_t = _expit(_logit(v[:, control]) + e)
        out.append(float((t["pw"] * v_t).sum()) - float(theta(law.probs, treated, control)))
    return np.array(out)


# --------------------------------------------------------------------------- IPSI

#: The odds multipliers of the incremental exact-law tests.
DELTAS: tuple[float, ...] = (0.5, 2.0)

#: The IPSI mutation hooks of :func:`ipsi_tmle`.
IPSI_MUTATIONS = ("no_g_tilt", "s4_g", "no_u_intercept", "u_initial")


def ipsi_blocks(deltas: Sequence[float] = DELTAS) -> tuple[tuple[float, int], ...]:
    r"""The incremental blocks ``(delta, which)`` in report order.

    :math:`\theta_{1,0}` is ``(1.0, 1)``; then :math:`\theta_{1,\delta}` (``which=1``) and
    :math:`\theta_{2,\delta}` (``which=2``) for each ``delta``.
    """
    return ((1.0, 1), *((delta, which) for delta in deltas for which in (1, 2)))


def ipsi_truth(law: MediationLaw, deltas: Sequence[float] = DELTAS) -> np.ndarray:
    """:func:`theta_ipsi` at each block of :func:`ipsi_blocks`."""
    return np.array([float(theta_ipsi(law.probs, *block)) for block in ipsi_blocks(deltas)])


def _shift(g1: Any, delta: float) -> tuple[Any, Any]:
    r""":math:`g_\delta(1 \mid w)` and :math:`D_\delta(w)^2` from :math:`g(1 \mid w)`."""
    denominator = delta * g1 + 1.0 - g1
    return delta * g1 / denominator, denominator**2


def _ratio_j(g1: np.ndarray, delta: float) -> np.ndarray:
    r""":math:`J_\delta(a, w) = g_\delta(a \mid w) / g(a \mid w)` as ``[w, a]``."""
    gd1, _ = _shift(g1, delta)
    return np.column_stack([(1.0 - gd1) / (1.0 - g1), gd1 / g1])


def _mediator_marginal(law: MediationLaw) -> np.ndarray:
    """``p(m | w)`` as ``[w, m]``."""
    p = law.probs
    return np.asarray(p.sum(axis=(1, 2, 4)) / p.sum(axis=(1, 2, 3, 4))[:, None])


def _u_table(b: np.ndarray, q: np.ndarray) -> np.ndarray:
    r""":math:`u(m, a, w) = \sum_z b(a, z, m, w) q(z \mid a, w)` as ``[w, a, m]``."""
    return np.asarray(np.einsum("wazm,waz->wam", b, q))


def _regress_w(law: MediationLaw, target: np.ndarray, *, wrong: bool) -> np.ndarray:
    """The pseudo-regression of a ``[w, m]`` target on ``W`` alone.

    ``wrong=False`` is :math:`\\sum_m f(w, m) p(m | w)`; ``wrong=True`` is its least-squares
    projection on ``(1, W code)`` under the law.
    """
    means = np.einsum("wm,wm->w", target, _mediator_marginal(law))
    if not wrong:
        return np.asarray(means)
    pw = law.probs.sum(axis=(1, 2, 3, 4))
    x = _design(law, 0.0)[:, [0, 2]]
    return np.asarray(x @ _wls(x, means, pw))


def ipsi_pseudo(
    law: MediationLaw, nuisance: Mapping[str, np.ndarray], *, wrong: bool = False
) -> dict[str, np.ndarray]:
    r"""The IPSI pseudo-regressions at the given ``b`` and ``q`` (plan X5 2.2).

    Returns
    -------
    dict
        ``ubar[w, a]`` (:math:`\bar u(a, w) = E[u(M, a, W) | A = a, W]`), ``dv[w, a]``
        (:math:`\Delta v(a, w) = E[b(a, 1, M, W) - b(a, 0, M, W) | A = a, W]`), ``ds[w, a]``
        (the same difference given ``W`` alone) and ``q2[w]``
        (:math:`E[u(M, 1, W) - u(M, 0, W) | W]`).  ``wrong=True`` takes each as the
        main-effects projection: logistic on ``(1, A, W code)`` for ``ubar``, least squares
        on ``(1, A, W code)`` for ``dv`` and on ``(1, W code)`` for ``ds`` and ``q2``.
    """
    b, q = np.asarray(nuisance["b"]), np.asarray(nuisance["q"])
    u = _u_table(b, q)
    ubar = np.column_stack(
        [regress(law, u, a, wrong=wrong, logistic=True) for a in range(law.arms)]
    )
    if law.has_z:
        diff = b[:, :, 1] - b[:, :, 0]
        dv = np.column_stack([regress(law, diff, a, wrong=wrong) for a in range(law.arms)])
        ds = np.column_stack([_regress_w(law, diff[:, a], wrong=wrong) for a in range(law.arms)])
    else:
        dv = ds = np.zeros((N_W, law.arms))
    q2 = _regress_w(law, u[:, 1] - u[:, 0], wrong=wrong)
    return {"ubar": ubar, "dv": dv, "ds": ds, "q2": q2}


def ipsi_eif(
    law: MediationLaw,
    nuisance: Mapping[str, np.ndarray],
    pseudo_tables: Mapping[str, np.ndarray],
    block: tuple[float, int],
    center: float,
) -> np.ndarray:
    r"""The EIF of one incremental block at the given nuisances, at every support point.

    Hejazi et al. (2023, Theorem 3.1 with Lemma 3.4) in the letters of Díaz et al. (2021), as
    plan X5 2.2 writes it, with :math:`u` read from the given ``b`` and ``q`` and
    :math:`q_1 = \bar u(1) - \bar u(0)`:

    .. math::

        D_{\theta_{1,\delta}} &= J_\delta \frac{q(Z)}{r(Z)} \{Y - b\} + J_\delta \Delta v
            \{Z - q(1)\} + J_\delta \{u(M, A) - \bar u(A)\}
            + \frac{\delta q_1 (A - g)}{D_\delta^2} + \sum_a \bar u(a) g_\delta(a) - \theta \\
        D_{\theta_{2,\delta}} &= \frac{g_\delta(A)}{h(A \mid M)} \frac{q(Z)}{r(Z)} \{Y - b\}
            + J_\delta \Delta s \{Z - q(1)\} + \frac{\delta q_2 (A - g)}{D_\delta^2}
            + \sum_a u(M, a) g_\delta(a) - \theta

    ``block`` is ``(delta, which)``; :math:`\theta_{1,0}` is ``(1.0, 1)``.  The result has the
    shape of :attr:`MediationLaw.probs`.
    """
    delta, which = block
    g, q, h, r, b = (np.asarray(nuisance[key]) for key in "gqhrb")
    ubar, dv, ds, q2 = (np.asarray(pseudo_tables[key]) for key in ("ubar", "dv", "ds", "q2"))
    g1 = g[:, 1]
    gd1, d2 = _shift(g1, delta)
    gd = np.column_stack([1.0 - gd1, gd1])
    jd = _ratio_j(g1, delta)
    u = _u_table(b, q)
    q1 = ubar[:, 1] - ubar[:, 0]
    out = np.zeros(law.probs.shape)
    for w, a, z, m, y in law.support:
        ratio = q[w, a, z] / r[w, a, m, z] if law.has_z else 1.0
        residual = y - b[w, a, z, m]
        z_residual = z - q[w, a, -1] if law.has_z else 0.0
        if which == 1:
            value = (
                jd[w, a] * ratio * residual
                + jd[w, a] * dv[w, a] * z_residual
                + jd[w, a] * (u[w, a, m] - ubar[w, a])
                + delta * q1[w] * (a - g1[w]) / d2[w]
                + ubar[w, 1] * gd1[w]
                + ubar[w, 0] * (1.0 - gd1[w])
            )
        else:
            value = (
                gd[w, a] / h[w, m, a] * ratio * residual
                + jd[w, a] * ds[w, a] * z_residual
                + delta * q2[w] * (a - g1[w]) / d2[w]
                + u[w, 1, m] * gd1[w]
                + u[w, 0, m] * (1.0 - gd1[w])
            )
        out[w, a, z, m, y] = value - center
    return out


def ipsi_gateaux(law: MediationLaw, block: tuple[float, int], *, step: float = 1e-30) -> np.ndarray:
    """The Gateaux derivative of :func:`theta_ipsi` at every support point, by complex step."""
    base = law.probs.astype(complex)
    out = np.zeros(law.probs.shape)
    for cell in law.support:
        mass = np.zeros_like(base)
        mass[cell] = 1.0
        out[cell] = np.imag(theta_ipsi((1.0 - 1j * step) * base + 1j * step * mass, *block))
    return out / step


def ipsi_one_step_limit(
    law: MediationLaw,
    nuisance: Mapping[str, np.ndarray],
    deltas: Sequence[float] = DELTAS,
    *,
    wrong_pseudo: bool = False,
) -> np.ndarray:
    """``P D(eta_1) - theta`` for each block of :func:`ipsi_blocks`."""
    tables_ = ipsi_pseudo(law, nuisance, wrong=wrong_pseudo)
    return np.array(
        [
            float((law.probs * ipsi_eif(law, nuisance, tables_, block, 0.0)).sum())
            - float(theta_ipsi(law.probs, *block))
            for block in ipsi_blocks(deltas)
        ]
    )


@dataclass(frozen=True)
class IPSIFit:
    """The population IPSI TMLE of :func:`ipsi_tmle`.

    Parameters
    ----------
    nuisance : dict
        The targeted ``g``, ``q`` and ``b`` with the fixed ``h`` and ``r``.
    pseudo : dict
        The targeted ``ubar`` with the fixed ``dv``, ``ds`` and ``q2``.
    estimates : ndarray
        The substitution estimate of each block of :func:`ipsi_blocks`.
    scores : dict
        The score of every column of the shipped tilts at the final state, by tilt (``"g"``,
        ``"u"``, ``"q"``, ``"b"``), whatever the mutation solved.
    passes : int
        The passes run.
    """

    nuisance: dict[str, np.ndarray]
    pseudo: dict[str, np.ndarray]
    estimates: np.ndarray
    scores: dict[str, np.ndarray]
    passes: int


class _IPSIColumns:
    """The tilt columns of plan X5 2.3 (IPSI) on the law's tables, one per block."""

    def __init__(
        self,
        law: MediationLaw,
        deltas: Sequence[float],
        pseudo_tables: Mapping[str, np.ndarray],
        r: np.ndarray,
        h: np.ndarray,
    ) -> None:
        self.law = law
        self.deltas = tuple(deltas)
        self.dv = pseudo_tables["dv"]
        self.ds = pseudo_tables["ds"]
        self.q2 = pseudo_tables["q2"]
        self.r = r
        self.h = h

    def g(self, g1: np.ndarray, ubar: np.ndarray, *, s4: bool = False) -> np.ndarray:
        """``[w, K]``: ``q1`` and, per ``delta``, ``delta q1 / D^2`` and ``delta q2 / D^2``.

        ``s4=True`` (M13) is the supplement's ``M_D = -delta q2 / D^2`` and
        ``M_I = delta (q2 - q1) / D^2`` per ``delta``, with no ``q1`` column.
        """
        q1 = ubar[:, 1] - ubar[:, 0]
        columns = [] if s4 else [q1]
        for delta in self.deltas:
            _, d2 = _shift(g1, delta)
            if s4:
                columns += [-delta * self.q2 / d2, delta * (self.q2 - q1) / d2]
            else:
                columns += [delta * q1 / d2, delta * self.q2 / d2]
        return np.column_stack(columns)

    def u(self, g1: np.ndarray, *, intercept: bool = True) -> np.ndarray:
        """``[K, w, a]``: the intercept and :math:`J_\\delta` per ``delta``."""
        columns = [np.ones((N_W, 2))] if intercept else []
        return np.stack(columns + [_ratio_j(g1, delta) for delta in self.deltas])

    def q(self, g1: np.ndarray) -> np.ndarray:
        """``[K, w, a]``: ``dv`` and, per ``delta``, ``J dv`` and ``J ds``."""
        columns = [self.dv]
        for delta in self.deltas:
            jd = _ratio_j(g1, delta)
            columns += [jd * self.dv, jd * self.ds]
        return np.stack(columns)

    def b(self, g1: np.ndarray, q: np.ndarray) -> np.ndarray:
        """``[K, w, a, z, m]``: ``q / r`` and, per ``delta``, ``J q / r`` and ``g_d / h q / r``."""
        ratio = q[:, :, :, None] / np.transpose(self.r, (0, 1, 3, 2))
        columns = [ratio]
        for delta in self.deltas:
            gd1, _ = _shift(g1, delta)
            gd = np.column_stack([1.0 - gd1, gd1])
            jd = _ratio_j(g1, delta)
            over_h = gd[:, :, None] / np.transpose(self.h, (0, 2, 1))
            columns += [jd[:, :, None, None] * ratio, over_h[:, :, None, :] * ratio]
        return np.stack(columns)


def ipsi_tmle(
    law: MediationLaw,
    nuisance: Mapping[str, np.ndarray],
    deltas: Sequence[float] = DELTAS,
    *,
    wrong_pseudo: bool = False,
    mutation: str | None = None,
    max_pass: int = 2000,
    tol: float = 1e-14,
) -> IPSIFit:
    r"""The population IPSI TMLE of plan X5 2.3 (IPSI) at the given nuisance limits.

    Each pass tilts ``g`` (on the ``g`` columns at the current ``g`` and :math:`\bar u`),
    then :math:`\bar u` (pseudo-outcome :math:`\tilde u` from the current ``b`` and ``q``),
    then ``q``, then ``b``, each a full logistic solve with no intercept of its own and one
    column per block, until every solved score is below ``tol``.  ``h``, ``r``, ``dv``,
    ``ds`` and ``q2`` stay at their initial values.  The estimates are the substitution of
    Hejazi et al. (2023, eq. (4.21)).

    ``mutation`` breaks one component: ``"no_g_tilt"`` (M12) skips the ``g`` tilt; ``"s4_g"``
    (M13) tilts ``g`` along the supplement's typeset covariates; ``"no_u_intercept"`` (M14)
    drops the :math:`\bar u` tilt's intercept; ``"u_initial"`` (M18) holds its pseudo-outcome
    at the initial :math:`\hat u`.  :attr:`IPSIFit.scores` reads the shipped columns in every
    case.
    """
    assert mutation is None or mutation in IPSI_MUTATIONS
    assert law.arms == 2
    g, q, h, r, b = (np.array(nuisance[key], dtype=float) for key in "gqhrb")
    pseudo_tables = ipsi_pseudo(law, nuisance, wrong=wrong_pseudo)
    columns = _IPSIColumns(law, deltas, pseudo_tables, r, h)
    g1 = g[:, 1].copy()
    ubar = pseudo_tables["ubar"].copy()
    u_initial = _u_table(b, q)
    grid = np.array(law.support)
    w, a, z, m, y = (grid[:, k] for k in range(5))
    weight = law.probs.reshape(-1)

    def scores(
        g1_: np.ndarray, q_: np.ndarray, b_: np.ndarray, ubar_: np.ndarray, *, shipped: bool
    ) -> dict[str, np.ndarray]:
        u_now = u_initial if (mutation == "u_initial" and not shipped) else _u_table(b_, q_)
        g_cols = columns.g(g1_, ubar_, s4=mutation == "s4_g" and not shipped)
        intercept = shipped or mutation != "no_u_intercept"
        u_cols = columns.u(g1_, intercept=intercept)[:, w, a].T
        out = {
            "g": g_cols[w].T @ (weight * (a - g1_[w])),
            "u": u_cols.T @ (weight * (u_now[w, a, m] - ubar_[w, a])),
            "b": columns.b(g1_, q_)[:, w, a, z, m] @ (weight * (y - b_[w, a, z, m])),
        }
        if law.has_z:
            out["q"] = columns.q(g1_)[:, w, a] @ (weight * (z - q_[w, a, 1]))
        if mutation == "no_g_tilt" and not shipped:
            out["g"] = np.zeros(1)
        return out

    passes = 0
    while passes < max_pass:
        passes += 1
        if mutation != "no_g_tilt":
            g_cols = columns.g(g1, ubar, s4=mutation == "s4_g")
            gamma = _solve(_logit(g1[w]), g_cols[w], a.astype(float), weight)
            g1 = _expit(_logit(g1) + g_cols @ gamma)
        target = u_initial if mutation == "u_initial" else _u_table(b, q)
        u_cols = columns.u(g1, intercept=mutation != "no_u_intercept")
        kappa = _solve(_logit(ubar[w, a]), u_cols[:, w, a].T, target[w, a, m], weight)
        ubar = _expit(_logit(ubar) + np.einsum("k,kwa->wa", kappa, u_cols))
        if law.has_z:
            q_cols = columns.q(g1)
            alpha = _solve(_logit(q[w, a, 1]), q_cols[:, w, a].T, z.astype(float), weight)
            q1 = _expit(_logit(q[:, :, 1]) + np.einsum("k,kwa->wa", alpha, q_cols))
            q = np.stack([1.0 - q1, q1], axis=2)
        b_cols = columns.b(g1, q)
        beta = _solve(_logit(b[w, a, z, m]), b_cols[:, w, a, z, m].T, y.astype(float), weight)
        b = _expit(_logit(b) + np.einsum("k,kwazm->wazm", beta, b_cols))
        solved = scores(g1, q, b, ubar, shipped=False)
        if max(float(np.max(np.abs(value))) for value in solved.values()) < tol:
            break
    g_t = np.column_stack([1.0 - g1, g1])
    u_t = _u_table(b, q)
    pw = law.probs.sum(axis=(1, 2, 3, 4))
    estimates = []
    for delta, which in ipsi_blocks(deltas):
        gd1, _ = _shift(g1, delta)
        if which == 1:
            inner = ubar[:, 1] * gd1 + ubar[:, 0] * (1.0 - gd1)
            estimates.append(float((pw * inner).sum()))
        else:
            per_cell = u_t[:, 1] * gd1[:, None] + u_t[:, 0] * (1.0 - gd1[:, None])
            estimates.append(float(np.einsum("wm,wm->", per_cell, law.probs.sum(axis=(1, 2, 4)))))
    return IPSIFit(
        nuisance={"g": g_t, "q": q, "b": b, "h": h, "r": r},
        pseudo={**pseudo_tables, "ubar": ubar},
        estimates=np.array(estimates),
        scores=scores(g1, q, b, ubar, shipped=True),
        passes=passes,
    )


def ipsi_tmle_limit(
    law: MediationLaw,
    nuisance: Mapping[str, np.ndarray],
    deltas: Sequence[float] = DELTAS,
    **kwargs: Any,
) -> np.ndarray:
    """:func:`ipsi_tmle`'s estimates minus the truth, per block of :func:`ipsi_blocks`."""
    return ipsi_tmle(law, nuisance, deltas, **kwargs).estimates - ipsi_truth(law, deltas)
