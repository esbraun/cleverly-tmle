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
