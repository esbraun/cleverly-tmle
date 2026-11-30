r"""Two nested laws for the Riesz engine's recursion, written longhand (plan 4, ``NESTED3``, ``SHIFT2``).

The implementation never enters this module (``tests/unit/test_oracle_independence.py``).

``NESTED3`` is a three-node law with censoring after the treatment at nodes 2 and 3. A unit
reveals

.. code-block:: text

    W, A1, L2, A2, C2, [L3, A3, C3, [Y]]

with ``W`` in three levels, binary ``A1``, ``L2``, ``A2``, ``L3``, ``Y``, a three-level ``A3``,
and ``C_t = 1`` meaning censored after node ``t``'s treatment. The regimen sets ``A1 = 1``,
``A2 = L2`` (dynamic) and ``A3 = 2``, and keeps every unit uncensored. Its mean is the
g-formula

.. math::

    \Psi = \sum_w P(w) \sum_{l_2} P(l_2 \mid w, 1) \sum_{l_3}
           P(l_3 \mid w, 1, l_2, l_2, C_2 = 0)\, P(Y = 1 \mid w, 1, l_2, l_2, l_3, 2, C_3 = 0).

Every stage representer is nonconstant: ``g_t`` and the censoring probabilities depend on the
history at each node. The law is realised exactly by one row per support point weighted by
its mass (:func:`nested_frame`), so a weighted fit's empirical law *is* the law.

``SHIFT2`` reads the cell masses of the ``UNIT`` law of :mod:`tests.discrete_law_longitudinal_mtp`
(doses ``{0, 1, 2, 3}`` at both nodes) and maps each node's dose by ``d(a) = min(a + 1, 3)``:

.. math::

    \Psi = \sum_{w, a_1} P(w, a_1)\, Q_1(w, d(a_1)), \qquad
    Q_1(w, a_1) = \sum_{l, a_2} P(l, a_2 \mid w, a_1)\, \bar Q(w, a_1, l, d(a_2)).

Both stage representers are density ratios ``g^d(a | h) / g(a | h)``, so ``alpha`` differs
from ``alpha_star`` on rows that enter the outer regression.

Each functional is analytic in the cell probabilities, so a complex step differentiates it
along the contamination path to full precision (:func:`nested_eif`, :func:`shift2_eif`).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from tests import discrete_law_longitudinal_mtp as unit

# ---------------------------------------------------------------------------- NESTED3

#: Absent variables of a censored unit are written as -1 in :data:`NESTED_SUPPORT`.
ABSENT = -1

#: ``P(W = w)``.
P_W = np.array([0.30, 0.45, 0.25])
#: The regimen: ``A1 = 1``, ``A2 = L2``, ``A3 = 2``.
D1, D3 = 1, 2

NAMES = ("W", "A1", "L2", "A2", "C2", "L3", "A3", "C3", "Y")


def _g1(w: int) -> float:
    return 0.35 + 0.175 * w


def _l2(w: int, a1: int) -> float:
    return 0.30 + 0.15 * w + 0.20 * a1


def _g2(w: int, a1: int, l2: int) -> float:
    return 0.25 + 0.10 * w + 0.20 * a1 + 0.15 * l2


def _c2(w: int, a1: int, l2: int, a2: int) -> float:
    """``P(C2 = 1 | ...)``, the probability of censoring after node 2."""
    return 0.10 + 0.05 * w + 0.10 * a1 + 0.06 * l2 - 0.04 * a2


def _l3(w: int, a1: int, l2: int, a2: int) -> float:
    return 0.20 + 0.10 * w + 0.10 * a1 + 0.20 * l2 + 0.15 * a2


def _g3(w: int, l2: int, a2: int, l3: int) -> np.ndarray:
    p2 = 0.25 + 0.10 * l3 + 0.10 * a2 + 0.05 * w
    p1 = 0.30 + 0.05 * l2 - 0.04 * w
    return np.array([1.0 - p1 - p2, p1, p2])


def _c3(w: int, l2: int, a2: int, l3: int, a3: int) -> float:
    return 0.08 + 0.04 * w + 0.05 * a2 + 0.06 * l2 - 0.03 * l3 + 0.02 * a3


def _y(w: int, a1: int, l2: int, a2: int, l3: int, a3: int) -> float:
    return 0.15 + 0.10 * w + 0.10 * a1 + 0.10 * l2 + 0.08 * a2 + 0.12 * l3 + 0.07 * a3


def _bern(p: float, x: int) -> float:
    return p if x == 1 else 1.0 - p


def _support() -> tuple[tuple[int, ...], ...]:
    points = []
    for w, a1, l2, a2 in itertools.product(range(3), range(2), range(2), range(2)):
        points.append((w, a1, l2, a2, 1, ABSENT, ABSENT, ABSENT, ABSENT))
        for l3, a3 in itertools.product(range(2), range(3)):
            points.append((w, a1, l2, a2, 0, l3, a3, 1, ABSENT))
            for y in range(2):
                points.append((w, a1, l2, a2, 0, l3, a3, 0, y))
    return tuple(points)


#: The support points, ordered as :func:`nested_frame` emits rows.
NESTED_SUPPORT = _support()


def _mass(point: tuple[int, ...]) -> float:
    w, a1, l2, a2, c2, l3, a3, c3, y = point
    p = P_W[w] * _bern(_g1(w), a1) * _bern(_l2(w, a1), l2) * _bern(_g2(w, a1, l2), a2)
    p *= _bern(_c2(w, a1, l2, a2), c2)
    if c2 == 1:
        return float(p)
    p *= _bern(_l3(w, a1, l2, a2), l3) * _g3(w, l2, a2, l3)[a3]
    p *= _bern(_c3(w, l2, a2, l3, a3), c3)
    if c3 == 1:
        return float(p)
    return float(p * _bern(_y(w, a1, l2, a2, l3, a3), y))


#: ``P(point)``, in support order.
NESTED_PROBS = np.array([_mass(point) for point in NESTED_SUPPORT])
_POINTS = np.array(NESTED_SUPPORT)


def nested_frame() -> pd.DataFrame:
    """One row per support point, with its mass as the column ``mass``.

    Absent variables of a censored unit are 0 (the censoring indicator says they are
    absent), and ``Y`` is NaN where it is not observed.
    """
    columns = {
        name: np.where(_POINTS[:, k] == ABSENT, 0.0, _POINTS[:, k]) for k, name in enumerate(NAMES)
    }
    columns["Y"] = np.where(_POINTS[:, 8] == ABSENT, np.nan, _POINTS[:, 8].astype(float))
    columns["mass"] = NESTED_PROBS.copy()
    return pd.DataFrame(columns)


def nested_sample(n: int, seed: int) -> pd.DataFrame:
    """``n`` independent units of ``NESTED3``, as a wide panel with observation indicators.

    ``O_t = 1`` means observed after node ``t``'s treatment (``O1`` is always one), and a
    censored unit's later variables are NaN.
    """
    rng = np.random.default_rng(seed)
    points = _POINTS[rng.choice(len(NESTED_PROBS), size=n, p=NESTED_PROBS)].astype(float)
    frame = pd.DataFrame(np.where(points == ABSENT, np.nan, points), columns=list(NAMES))
    frame["O1"] = 1.0
    frame["O2"] = 1.0 - frame["C2"]
    frame["O3"] = 1.0 - frame["C3"]
    return frame


def _m(probs: Any, **pattern: int) -> Any:
    keep = np.ones(len(NESTED_SUPPORT), dtype=bool)
    for name, value in pattern.items():
        keep &= _POINTS[:, NAMES.index(name)] == value
    return np.sum(np.asarray(probs)[keep])


def nested_functional(probs: Any) -> Any:
    """``Psi`` of the regimen at the cell probabilities ``probs`` (real or complex)."""
    total = 0.0
    for w in range(3):
        inner = 0.0
        for l2 in range(2):
            p_l2 = _m(probs, W=w, A1=D1, L2=l2) / _m(probs, W=w, A1=D1)
            a2 = l2
            node3 = 0.0
            for l3 in range(2):
                base = {"W": w, "A1": D1, "L2": l2, "A2": a2, "C2": 0}
                p_l3 = _m(probs, **base, L3=l3) / _m(probs, **base)
                at = dict(base, L3=l3, A3=D3, C3=0)
                q = _m(probs, **at, Y=1) / _m(probs, **at)
                node3 = node3 + p_l3 * q
            inner = inner + p_l2 * node3
        total = total + _m(probs, W=w) * inner
    return total


def nested_eif(*, step: float = 1e-30) -> np.ndarray:
    """The efficient influence function at every support point, by complex step."""
    out = np.empty(len(NESTED_SUPPORT))
    for point in range(len(NESTED_SUPPORT)):
        direction = -NESTED_PROBS.astype(complex)
        direction[point] += 1.0
        out[point] = float(np.imag(nested_functional(NESTED_PROBS + 1j * step * direction)) / step)
    return out


#: The truth.
NESTED_TRUTH = float(nested_functional(NESTED_PROBS))


# The true nuisances, as functions of a frame's columns, from the cell masses.


def _cond(probs: Any, numerator: dict[str, int], denominator: dict[str, int]) -> float:
    return float(_m(probs, **numerator) / _m(probs, **denominator))


def outcome_mean(w: int, a1: int, l2: int, a2: int, l3: int, a3: int) -> float:
    """``E[Y | W, A1, L2, A2, C2 = 0, L3, A3, C3 = 0]``."""
    at = {"W": w, "A1": a1, "L2": l2, "A2": a2, "C2": 0, "L3": l3, "A3": a3, "C3": 0}
    return _cond(NESTED_PROBS, dict(at, Y=1), at)


def node2_mean(w: int, a1: int, l2: int, a2: int) -> float:
    """``E[Q3(H3, A3 = 2) | W, A1, L2, A2, C2 = 0]``, the true node-2 regression."""
    base = {"W": w, "A1": a1, "L2": l2, "A2": a2, "C2": 0}
    return sum(
        _cond(NESTED_PROBS, dict(base, L3=l3), base) * outcome_mean(w, a1, l2, a2, l3, D3)
        for l3 in range(2)
    )


def node1_mean(w: int, a1: int) -> float:
    """``E[Q2(H2, A2 = L2) | W, A1]``, the true node-1 regression."""
    base = {"W": w, "A1": a1}
    return sum(
        _cond(NESTED_PROBS, dict(base, L2=l2), base) * node2_mean(w, a1, l2, l2) for l2 in range(2)
    )


def node_factors(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each row's treatment and censoring probabilities under the true law.

    ``g1`` is ``P(A1 = 1 | W)``; ``g2`` is ``P(A2 = L2 | W, A1, L2)``; ``c2`` is
    ``P(C2 = 0 | W, A1, L2, A2)`` at the row's ``A2``; ``g3`` is ``P(A3 = 2 | H3)``; ``c3``
    and ``c3_star`` are ``P(C3 = 0 | H3, A3)`` at the row's ``A3`` and at ``A3 = 2``; ``c2_star``
    is ``P(C2 = 0 | ...)`` at ``A2 = L2``.
    """
    rows = frame[["W", "A1", "L2", "A2", "L3", "A3"]].to_numpy(dtype=int)
    out: dict[str, list[float]] = {
        key: [] for key in ("g1", "g2", "c2", "c2_star", "g3", "c3", "c3_star")
    }
    for w, a1, l2, a2, l3, a3 in rows:
        out["g1"].append(_cond(NESTED_PROBS, {"W": w, "A1": 1}, {"W": w}))
        h2 = {"W": w, "A1": a1, "L2": l2}
        out["g2"].append(_cond(NESTED_PROBS, dict(h2, A2=l2), h2))
        out["c2"].append(_cond(NESTED_PROBS, dict(h2, A2=a2, C2=0), dict(h2, A2=a2)))
        out["c2_star"].append(_cond(NESTED_PROBS, dict(h2, A2=l2, C2=0), dict(h2, A2=l2)))
        h3 = {"W": w, "A1": a1, "L2": l2, "A2": a2, "C2": 0, "L3": l3}
        if _m(NESTED_PROBS, **h3) > 0:
            out["g3"].append(_cond(NESTED_PROBS, dict(h3, A3=D3), h3))
            out["c3"].append(_cond(NESTED_PROBS, dict(h3, A3=a3, C3=0), dict(h3, A3=a3)))
            out["c3_star"].append(_cond(NESTED_PROBS, dict(h3, A3=D3, C3=0), dict(h3, A3=D3)))
        else:
            out["g3"].append(1.0)
            out["c3"].append(1.0)
            out["c3_star"].append(1.0)
    return {key: np.array(values) for key, values in out.items()}


# ---------------------------------------------------------------------------- SHIFT2


def shift(a: Any) -> Any:
    """``d(a) = min(a + 1, 3)`` on the dose indices of the ``UNIT`` law."""
    return np.minimum(np.asarray(a) + 1, 3)


SHIFT_SUPPORT = unit.SUPPORT
SHIFT_PROBS = unit.PROBS


def _q(probs: Any, w: int, a1: int, l2: int, a2: int) -> Any:
    num = np.asarray(probs)[list(unit._index(w=w, a1=a1, l2=l2, a2=a2, y=1))].sum()
    den = np.asarray(probs)[list(unit._index(w=w, a1=a1, l2=l2, a2=a2))].sum()
    return num / den


def _mass2(probs: Any, **pattern: int) -> Any:
    return np.asarray(probs)[list(unit._index(**pattern))].sum()


def shift2_q1(probs: Any, w: int, a1: int) -> Any:
    """``Q_1(w, a1) = E[Qbar(W, A1, L, d(A2)) | W = w, A1 = a1]``."""
    base = _mass2(probs, w=w, a1=a1)
    total = 0.0
    for l2, a2 in itertools.product(range(2), range(4)):
        p = _mass2(probs, w=w, a1=a1, l2=l2, a2=a2) / base
        total = total + p * _q(probs, w, a1, l2, int(shift(a2)))
    return total


def shift2_functional(probs: Any) -> Any:
    """``Psi`` of ``SHIFT2`` at the cell probabilities ``probs``."""
    total = 0.0
    for w, a1 in itertools.product(range(2), range(4)):
        total = total + _mass2(probs, w=w, a1=a1) * shift2_q1(probs, w, int(shift(a1)))
    return total


def shift2_eif(*, step: float = 1e-30) -> np.ndarray:
    """The efficient influence function of ``SHIFT2`` at every support point."""
    base = np.asarray(SHIFT_PROBS, dtype=float)
    out = np.empty(len(SHIFT_SUPPORT))
    for point in range(len(SHIFT_SUPPORT)):
        direction = -base.astype(complex)
        direction[point] += 1.0
        out[point] = float(np.imag(shift2_functional(base + 1j * step * direction)) / step)
    return out


SHIFT2_TRUTH = float(shift2_functional(np.asarray(SHIFT_PROBS, dtype=float)))


def shift2_frame() -> pd.DataFrame:
    """One row per support point of the ``UNIT`` law, doses as indices, mass in ``mass``."""
    points = np.array(SHIFT_SUPPORT, dtype=float)
    return pd.DataFrame(
        {
            "W": points[:, 0],
            "A1": points[:, 1],
            "L2": points[:, 2],
            "A2": points[:, 3],
            "Y": points[:, 4],
            "mass": np.asarray(SHIFT_PROBS, dtype=float),
        }
    )


def shift2_ratio(node: int, frame: pd.DataFrame, dose: Any) -> np.ndarray:
    """``g^d_t(a | h) / g_t(a | h)`` at each row's history and at ``dose``.

    ``g^d_t(a | h) = sum over a' with d(a') = a of g_t(a' | h)``: the law of the mapped dose.
    """
    probs = np.asarray(SHIFT_PROBS, dtype=float)
    rows = frame[["W", "A1", "L2"]].to_numpy(dtype=int)
    doses = np.asarray(dose, dtype=int)
    out = np.empty(len(frame))
    for i, ((w, a1, l2), a) in enumerate(zip(rows, doses, strict=True)):
        if node == 1:
            g = np.array([_mass2(probs, w=w, a1=k) for k in range(4)])
        else:
            g = np.array([_mass2(probs, w=w, a1=a1, l2=l2, a2=k) for k in range(4)])
        g = g / g.sum()
        mapped = sum(g[k] for k in range(4) if int(shift(k)) == a)
        out[i] = mapped / g[a]
    return out
