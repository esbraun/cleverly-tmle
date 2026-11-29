r"""Finite laws for the blip projection, and its functional and curve by enumeration.

The blip projection of node :math:`t` and level :math:`a` is

.. math::

    \beta_{t,a} = M_t^{-1} E^\ast[w_t \varphi_t \gamma_t(\cdot, a)], \qquad
    M_t = E^\ast[w_t \varphi_t \varphi_t^\top],

where :math:`\gamma_t(h, a) = \mu_t(h, a) - \mu_t(h, r_t)`, :math:`\mu_t(h, a)` is the mean outcome
given :math:`H_t = h` with :math:`A_t = a`, every later node at its reference and censoring
prevented, and :math:`E^\ast` is the law of :math:`H_t` with censoring before :math:`t`
prevented.  Everything here is computed from the table of observed trajectories, as ratios of
sums of the trajectory probabilities, so the functional is analytic in those probabilities and
:func:`gateaux` takes its derivative by a complex step.  Nothing reads :mod:`cleverly`: the
truths, the curves and the structural limits are this module's own arithmetic.

A law lists its variables in time order.  Each node :math:`s` holds its covariates, its
treatment ``A<s>`` and its censoring indicator ``C<s>`` (one means still observed), and the
outcome ``Y`` is binary with mean :attr:`Law.outcome`.  Laying the trajectories out as rows
with weights equal to their probabilities makes the weighted empirical law equal to the law, so
a fit with saturated learners returns the population solution.

The laws follow ``rows/X99`` section 5.2 of the plan: P (censoring at nodes 2 and 3), P0 (P
without censoring), P2 (P with the product feature), K (a three-level node 2) and S (linear
conditionals, every blip in the span of its features).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

Path = dict[str, float]
Distribution = Sequence[tuple[float, float]]


def expit(value: float) -> float:
    return float(1.0 / (1.0 + np.exp(-value)))


def bern(probability: float) -> list[tuple[float, float]]:
    """A 0/1 variable with ``P(1) = probability``."""
    return [(0.0, 1.0 - probability), (1.0, probability)]


def softmax(*scores: float) -> list[tuple[float, float]]:
    """A variable on ``0, 1, ...`` with multinomial-logistic probabilities."""
    weights = np.exp(np.asarray(scores, dtype=float))
    weights = weights / weights.sum()
    return [(float(level), float(p)) for level, p in enumerate(weights)]


@dataclass(frozen=True)
class Var:
    """One variable: its name, its kind (``W``, ``L``, ``A`` or ``C``), node and law."""

    name: str
    kind: str
    node: int
    law: Callable[[Path], Distribution]


@dataclass(frozen=True)
class Law:
    """A finite longitudinal law with a binary end-of-study outcome."""

    name: str
    variables: tuple[Var, ...]
    outcome: Callable[[Path], float]
    #: Per declared node, the feature names, the intercept first.
    features: Mapping[int, tuple[str, ...]]
    #: The projection weight of every node, a function of the history.
    weight: Callable[[Path], float] = field(default=lambda h: 1.0 + 0.5 * h["W"])
    #: The reference level of every node.
    reference: float = 0.0

    @property
    def n_nodes(self) -> int:
        return sum(1 for v in self.variables if v.kind == "A")

    @property
    def treatments(self) -> list[str]:
        return [v.name for v in self.variables if v.kind == "A"]

    @property
    def censoring(self) -> list[str]:
        return [v.name for v in self.variables if v.kind == "C"]

    @property
    def baseline(self) -> list[str]:
        return [v.name for v in self.variables if v.kind == "W"]

    @property
    def time_varying(self) -> list[list[str]]:
        return [
            [v.name for v in self.variables if v.kind == "L" and v.node == t]
            for t in range(1, self.n_nodes + 1)
        ]

    @property
    def censored(self) -> bool:
        return bool(self.censoring)

    def levels(self, node: int) -> list[float]:
        """The levels of node ``node``'s treatment."""
        found: set[float] = set()
        name = self.treatments[node - 1]
        for path, _ in _paths(self):
            if name in path:
                found.add(path[name])
        return sorted(found)

    def history(self, node: int) -> list[str]:
        """The names of :math:`H_t`: baseline, covariates through ``node``, earlier treatments."""
        return [
            v.name
            for v in self.variables
            if v.kind == "W"
            or (v.kind == "L" and v.node <= node)
            or (v.kind == "A" and v.node < node)
        ]

    def phi(self, node: int, history: Mapping[str, Any]) -> np.ndarray:
        """The features of ``node`` at ``history``: ``intercept`` and products ``X*Y``."""
        values = []
        for feature in self.features[node]:
            if feature == "intercept":
                values.append(1.0)
                continue
            value = 1.0
            for factor in feature.split("*"):
                value *= float(history[factor])
            values.append(value)
        return np.asarray(values)

    @cached_property
    def support(self) -> list[tuple[Path, float]]:
        """Every observed trajectory of positive probability, with its probability."""
        return _observed(self)


def _paths(law: Law) -> list[tuple[Path, float]]:
    """Every full path, censoring ignored, with its probability."""
    out: list[tuple[Path, float]] = [({}, 1.0)]
    for variable in law.variables:
        if variable.kind == "C":
            continue
        grown = []
        for path, mass in out:
            for value, p in variable.law(path):
                if p > 0.0:
                    grown.append(({**path, variable.name: value}, mass * p))
        out = grown
    return out


def _observed(law: Law) -> list[tuple[Path, float]]:
    """The observed trajectories: a censored unit stops at its censoring indicator."""
    out: list[tuple[Path, float]] = []

    def grow(index: int, path: Path, mass: float) -> None:
        if index == len(law.variables):
            q = law.outcome(path)
            for y, p in ((0.0, 1.0 - q), (1.0, q)):
                if p > 0.0:
                    out.append(({**path, "Y": y}, mass * p))
            return
        variable = law.variables[index]
        for value, p in variable.law(path):
            if p <= 0.0:
                continue
            step = {**path, variable.name: value}
            if variable.kind == "C" and value == 0.0:
                out.append((step, mass * p))
            else:
                grow(index + 1, step, mass * p)

    grow(0, {}, 1.0)
    assert abs(sum(p for _, p in out) - 1.0) < 1e-12
    return out


def columns(law: Law) -> list[str]:
    """The frame's columns, in time order, then ``Y``."""
    return [v.name for v in law.variables] + ["Y"]


def frame(law: Law, *, copies: int = 1, observation: Any = None) -> pd.DataFrame:
    """One row per trajectory and copy; ``p`` is its probability times its observation weight.

    A node the unit never reached is ``nan``.  ``copies`` lays each trajectory out once per
    fold, with ``fold`` naming the copy, so every training fold of a split by ``fold`` holds
    the whole law.  ``observation`` is a weight per trajectory, which tilts the law.
    """
    names = columns(law)
    tilt = np.ones(len(law.support)) if observation is None else np.asarray(observation)
    rows = []
    for copy in range(copies):
        for (path, mass), extra in zip(law.support, tilt, strict=True):
            row = {name: path.get(name, np.nan) for name in names}
            row["p"] = mass * float(extra) / copies
            row["fold"] = copy
            rows.append(row)
    return pd.DataFrame(rows)


def probabilities(law: Law) -> np.ndarray:
    """The trajectory probabilities, in support order."""
    return np.asarray([mass for _, mass in law.support])


# ------------------------------------------------------------------------- the functional


class _Table:
    """The trajectory table at probabilities ``probs``: conditional means as ratios of sums."""

    def __init__(self, law: Law, probs: np.ndarray) -> None:
        self.law = law
        self.probs = probs
        names = columns(law)
        self.values = {
            name: np.asarray([path.get(name, np.nan) for path, _ in law.support], dtype=float)
            for name in names
        }

    def observed_through(self, node: int) -> np.ndarray:
        mask = np.ones(len(self.probs), dtype=bool)
        for name in self.law.censoring[:node]:
            mask &= self.values[name] == 1.0
        return mask

    def matching(self, fixed: Mapping[str, float]) -> np.ndarray:
        mask = np.ones(len(self.probs), dtype=bool)
        for name, value in fixed.items():
            mask &= self.values[name] == value
        return mask

    def mean(self, target: np.ndarray, mask: np.ndarray) -> Any:
        return np.sum(self.probs * np.where(mask, target, 0.0)) / np.sum(self.probs * mask)

    def mass(self, mask: np.ndarray) -> Any:
        return np.sum(self.probs * mask)


def _node_names(law: Law, node: int) -> tuple[list[str], str, str | None]:
    """The covariates measured at ``node + 1``, node ``node``'s treatment and censoring."""
    later = [v.name for v in law.variables if v.kind == "L" and v.node == node + 1]
    censoring = law.censoring[node - 1] if law.censored else None
    return later, law.treatments[node - 1], censoring


def mu(table: _Table, node: int, history: Mapping[str, float], level: float) -> Any:
    r""":math:`\mu_t(h, a)`: the sequential regression with every later node at its reference."""
    law = table.law

    def regress(s: int, path: Mapping[str, float], a: float) -> Any:
        later, treatment, censoring = _node_names(law, s)
        fixed = {**path, treatment: a}
        mask = table.matching(fixed)
        if censoring is not None:
            mask &= table.values[censoring] == 1.0
        if s == law.n_nodes:
            return table.mean(table.values["Y"], mask)
        total: Any = 0.0
        for key in itertools.product(*(sorted(set(table.values[n][mask])) for n in later)):
            cell = mask & table.matching(dict(zip(later, key, strict=True)))
            share = table.mass(cell) / table.mass(mask)
            total = total + share * regress(
                s + 1, {**fixed, **dict(zip(later, key, strict=True))}, law.reference
            )
        return total

    return regress(node, history, level)


def history_law(table: _Table, node: int) -> list[tuple[Path, Any]]:
    """The law of :math:`H_t` with censoring before ``node`` prevented."""
    law = table.law
    first = [v.name for v in law.variables if v.kind == "W" or (v.kind == "L" and v.node == 1)]
    rows: list[tuple[Path, Any]] = []
    full = np.ones(len(table.probs), dtype=bool)
    for key in itertools.product(*(sorted(set(table.values[n])) for n in first)):
        cell = table.matching(dict(zip(first, key, strict=True)))
        if table.mass(cell) != 0:
            rows.append((dict(zip(first, key, strict=True)), table.mass(cell) / table.mass(full)))
    for s in range(1, node):
        later, treatment, _censoring = _node_names(law, s)
        grown: list[tuple[Path, Any]] = []
        for path, mass in rows:
            before = table.matching(path) & table.observed_through(s - 1)
            for a in sorted(set(table.values[treatment][before])):
                given = before & (table.values[treatment] == a)
                share = table.mass(given) / table.mass(before)
                kept = given & table.observed_through(s)
                for key in itertools.product(*(sorted(set(table.values[n][kept])) for n in later)):
                    cell = kept & table.matching(dict(zip(later, key, strict=True)))
                    p = table.mass(cell) / table.mass(kept)
                    grown.append(
                        (
                            {**path, treatment: a, **dict(zip(later, key, strict=True))},
                            mass * share * p,
                        )
                    )
        rows = grown
    return rows


def projection(
    law: Law,
    node: int,
    probs: np.ndarray | None = None,
    *,
    weight: Callable[[Path], float] | None = None,
) -> Any:
    """:math:`\\beta_t`, ``(p_t, J_t - 1)``: one column per non-reference level."""
    table = _Table(law, probabilities(law) if probs is None else probs)
    weight = law.weight if weight is None else weight
    contrasts = [level for level in law.levels(node) if level != law.reference]
    p = len(law.features[node])
    gram: Any = np.zeros((p, p), dtype=table.probs.dtype)
    moment: Any = np.zeros((p, len(contrasts)), dtype=table.probs.dtype)
    for history, mass in history_law(table, node):
        phi = law.phi(node, history)
        w = weight(history)
        gram = gram + mass * w * np.outer(phi, phi)
        base = mu(table, node, history, law.reference)
        for j, level in enumerate(contrasts):
            moment[:, j] = moment[:, j] + mass * w * phi * (mu(table, node, history, level) - base)
    return np.linalg.solve(gram, moment)


def gateaux(
    law: Law,
    node: int,
    point: int,
    *,
    weight: Callable[[Path], float] | None = None,
    base: np.ndarray | None = None,
    step: float = 1e-30,
) -> np.ndarray:
    """The derivative of :func:`projection` toward the point mass at trajectory ``point``."""
    probs = np.asarray(probabilities(law) if base is None else base, dtype=complex)
    mass = np.zeros_like(probs)
    mass[point] = 1.0
    perturbed = (1.0 - 1j * step) * probs + 1j * step * mass
    return np.asarray(np.imag(projection(law, node, perturbed, weight=weight)) / step).ravel(
        order="F"
    )


def eif(
    law: Law,
    node: int,
    *,
    weight: Callable[[Path], float] | None = None,
    base: np.ndarray | None = None,
) -> np.ndarray:
    """The curve of :func:`projection` at every trajectory, ``(n_support, p_t (J_t - 1))``."""
    return np.vstack(
        [gateaux(law, node, point, weight=weight, base=base) for point in range(len(law.support))]
    )


def tilted(law: Law, observation: np.ndarray) -> np.ndarray:
    """The trajectory probabilities of the law tilted by a weight per trajectory."""
    probs = probabilities(law) * np.asarray(observation, dtype=float)
    return probs / probs.sum()


def treatment_probability(law: Law, node: int, history: Mapping[str, float]) -> float:
    """:math:`P(A_t = 1 \\mid H_t)` read from the law's own conditional."""
    variable = next(v for v in law.variables if v.kind == "A" and v.node == node)
    return dict(variable.law(dict(history)))[1.0]


def structural_last_node(law: Law) -> np.ndarray:
    """The g-estimation limit at the last node: the projection with weight :math:`g(1 - g)`.

    At the last node the structural estimating equation with exact nuisances is
    :math:`E[g(1 - g)\\varphi(\\gamma - \\varphi^\\top\\psi)] = 0`, so its limit is the
    projection with that weight whatever the blip.
    """
    node = law.n_nodes

    def weight(history: Path) -> float:
        g = treatment_probability(law, node, history)
        return g * (1.0 - g)

    return np.asarray(projection(law, node, weight=weight)).real


def structural_limit(law: Law) -> dict[int, np.ndarray]:
    r"""The g-estimation limit at every node of an uncensored law with a binary treatment.

    With the exact treatment mechanism, the structural estimating equation at node :math:`t`
    is :math:`E[(A_t - g_t)\varphi_t\{\tilde Y_{t+1} - A_t\varphi_t^\top\psi_t
    - m_t(H_t)\}] = 0` with the blipped-down outcome
    :math:`\tilde Y_{t+1} = Y - \sum_{s > t} A_s\varphi_s^\top\psi_s`. The term in
    :math:`m_t` has mean zero whatever :math:`m_t`, so, solved from the last node back,
    :math:`\psi_t = E[g_t(1 - g_t)\varphi_t\varphi_t^\top]^{-1}
    E[(A_t - g_t)\varphi_t\tilde Y_{t+1}]`. At the last node this is
    :func:`structural_last_node`. Each array is ``(p_t, 1)``, as :func:`projection` returns.
    """
    assert not any(_censors(law)) and law.reference == 0.0
    assert set(law.features) == set(range(1, law.n_nodes + 1))
    support = law.support
    blipped = np.asarray([path["Y"] for path, _ in support], dtype=float)
    mass = probabilities(law)
    limits: dict[int, np.ndarray] = {}
    for node in range(law.n_nodes, 0, -1):
        treatment = law.treatments[node - 1]
        assert law.levels(node) == [0.0, 1.0]
        phi = np.vstack([law.phi(node, path) for path, _ in support])
        a = np.asarray([path[treatment] for path, _ in support], dtype=float)
        g = np.asarray([treatment_probability(law, node, path) for path, _ in support])
        gram = (mass * g * (1.0 - g) * phi.T) @ phi
        moment = (mass * (a - g) * phi.T) @ blipped
        psi = np.linalg.solve(gram, moment)
        limits[node] = psi[:, None]
        blipped = blipped - a * (phi @ psi)
    return limits


# ------------------------------------------------------------------------------ the laws


def _base(
    *,
    censoring: bool,
    linear: bool = False,
    three_levels: bool = False,
) -> tuple[Var, ...]:
    def l2(h: Path) -> Distribution:
        if linear:
            return bern(0.3 + 0.2 * h["W"] + 0.3 * h["A1"])
        return bern(expit(-0.2 + 0.5 * h["W"] + 0.7 * h["A1"]))

    def a2(h: Path) -> Distribution:
        if three_levels:
            return softmax(
                0.0,
                -0.4 + 0.8 * h["L2"] + 0.5 * h["A1"] - 0.3 * h["W"],
                -0.8 + 0.5 * h["L2"] + 0.3 * h["A1"] + 0.2 * h["W"],
            )
        return bern(expit(-0.4 + 0.8 * h["L2"] + 0.5 * h["A1"] - 0.3 * h["W"]))

    def l3(h: Path) -> Distribution:
        if linear:
            return bern(0.2 + 0.3 * h["L2"] + 0.2 * h["A2"] + 0.1 * h["A1"])
        one, two = float(h["A2"] == 1.0), float(h["A2"] == 2.0)
        return bern(expit(-0.1 + 0.6 * h["L2"] + 0.6 * one + 0.3 * two - 0.3 * h["A1"]))

    def a3(h: Path) -> Distribution:
        return bern(expit(-0.2 + 0.7 * h["L3"] + 0.4 * float(h["A2"] > 0.0)))

    def c2(h: Path) -> Distribution:
        return bern(expit(2.2 - 0.6 * h["L2"] - 0.4 * float(h["A2"] > 0.0)))

    def c3(h: Path) -> Distribution:
        return bern(expit(2.4 - 0.5 * h["L3"] - 0.3 * h["A3"]))

    def kept(h: Path) -> Distribution:
        del h
        return [(1.0, 1.0)]

    return (
        Var("W", "W", 0, lambda h: bern(0.5)),
        Var("A1", "A", 1, lambda h: bern(expit(-0.3 + 0.6 * h["W"]))),
        Var("C1", "C", 1, kept),
        Var("L2", "L", 2, l2),
        Var("A2", "A", 2, a2),
        Var("C2", "C", 2, c2 if censoring else kept),
        Var("L3", "L", 3, l3),
        Var("A3", "A", 3, a3),
        Var("C3", "C", 3, c3 if censoring else kept),
    )


def _outcome_p(h: Path) -> float:
    return expit(
        -0.6
        + 0.5 * h["W"]
        + 0.6 * h["L3"]
        + h["A1"] * (0.4 + 1.2 * h["W"])
        + h["A2"] * (0.5 + 0.9 * h["L2"] * h["A1"] - 0.6 * h["L2"] + 1.5 * h["W"])
        + h["A3"] * (0.3 + 0.5 * h["L3"])
    )


def _outcome_k(h: Path) -> float:
    one, two = float(h["A2"] == 1.0), float(h["A2"] == 2.0)
    return expit(
        -0.6
        + 0.5 * h["W"]
        + 0.6 * h["L3"]
        + h["A1"] * (0.4 + 1.2 * h["W"])
        + one * (0.5 + 0.9 * h["L2"] * h["A1"] - 0.6 * h["L2"] + 1.5 * h["W"])
        + two * (0.2 - 0.4 * h["L2"] + 0.8 * h["W"])
        + h["A3"] * (0.3 + 0.5 * h["L3"])
    )


def _outcome_s(h: Path) -> float:
    return (
        0.2
        + 0.1 * h["W"]
        + 0.15 * h["L3"]
        + h["A1"] * (0.1 + 0.05 * h["W"])
        + h["A2"] * (0.12 + 0.1 * h["L2"] - 0.08 * h["A1"])
        + h["A3"] * (0.08 + 0.05 * h["L3"])
    )


FEATURES: dict[int, tuple[str, ...]] = {
    1: ("intercept", "W"),
    2: ("intercept", "L2", "A1"),
    3: ("intercept", "L3"),
}


def law_p() -> Law:
    """P: censoring at nodes 2 and 3 only, so at or after each of nodes 1 and 2."""
    return Law("P", _base(censoring=True), _outcome_p, {1: FEATURES[1], 2: FEATURES[2]})


def law_p0() -> Law:
    """P0: P without censoring, every node declared."""
    return Law("P0", _base(censoring=False), _outcome_p, FEATURES)


def law_p2() -> Law:
    """P2: P with the product ``L2*A1`` declared at node 2."""
    return replace(law_p(), name="P2", features={2: (*FEATURES[2], "L2*A1")})


def law_k() -> Law:
    """K: P with a three-level node 2 (multinomial logistic), reference level 0."""
    return Law(
        "K",
        _base(censoring=True, three_levels=True),
        _outcome_k,
        {1: FEATURES[1], 2: FEATURES[2]},
    )


def law_s() -> Law:
    """S: linear-probability conditionals, every blip in the span; no censoring."""
    return Law("S", _base(censoring=False, linear=True), _outcome_s, FEATURES)


LAWS: dict[str, Callable[[], Law]] = {
    "P": law_p,
    "P0": law_p0,
    "P2": law_p2,
    "K": law_k,
    "S": law_s,
}


def fit_columns(law: Law) -> dict[str, Any]:
    """The column roles of :meth:`BlipProjection.fit` for ``law``'s frame."""
    return {
        "outcome": "Y",
        "treatment": law.treatments,
        "baseline": law.baseline,
        "time_varying": law.time_varying,
        "censoring": law.censoring if any(_censors(law)) else None,
    }


def _censors(law: Law) -> list[bool]:
    return [any(path.get(name) == 0.0 for path, _ in law.support) for name in law.censoring]


def frame_features(law: Law) -> dict[int, list[Any]]:
    """``features=`` for :class:`BlipProjection`: each node's terms, a tuple for a product."""
    return {
        node: [
            tuple(name.split("*")) if "*" in name else name for name in names if name != "intercept"
        ]
        for node, names in law.features.items()
    }
