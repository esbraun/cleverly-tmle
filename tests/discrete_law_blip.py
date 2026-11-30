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

A curve law (``Law.kind`` ``"survival"`` or ``"repeated"``) has no end-of-study ``Y``.  Its node
:math:`s` ends with an event ``Y<s>`` (kind ``Y``: absorbing, a unit with the event leaves) or a
repeated outcome ``Y<s>`` (kind ``O``: not absorbing, and part of the history after it), and the
blip is taken on the risk, or the mean, at a horizon :math:`h`.  A variable of kind ``D`` is a
second absorbing cause: with ``Law.eliminated`` it is prevented, as censoring is, and otherwise it
competes.  On a survival law the projection weight carries :math:`1\{\text{at risk at } t\}`,
so the projection is over the histories of the units still at risk at the node.  Laws V
(survival), R (repeated) and El (survival with node-1 censoring and an eliminated second cause)
are of this kind.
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
    """A finite longitudinal law: a binary end-of-study outcome, or a curve outcome."""

    name: str
    variables: tuple[Var, ...]
    outcome: Callable[[Path], float] | None
    #: Per declared node, the feature names, the intercept first.
    features: Mapping[int, tuple[str, ...]]
    #: The projection weight of every node, a function of the history.
    weight: Callable[[Path], float] = field(default=lambda h: 1.0 + 0.5 * h["W"])
    #: The reference level of every node.
    reference: float = 0.0
    #: ``"end_of_study"``, ``"survival"`` or ``"repeated"``.
    kind: str = "end_of_study"
    #: Whether the variables of kind ``D`` are prevented, as ``eliminate=`` declares.
    eliminated: bool = False
    #: The horizons of a curve law's fit, each a node counted from one.
    horizons: tuple[int, ...] = ()

    @property
    def curve(self) -> bool:
        return self.kind != "end_of_study"

    @property
    def events(self) -> list[str]:
        """The event (or repeated outcome) columns of a curve law, in node order."""
        return [v.name for v in self.variables if v.kind in ("Y", "O")]

    @property
    def competing(self) -> list[str]:
        """The columns of the second cause, in node order."""
        return [v.name for v in self.variables if v.kind == "D"]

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
        """The names of :math:`H_t`: baseline, covariates through ``node``, earlier treatments.

        A repeated outcome before ``node`` is a covariate of the history.
        """
        return [
            v.name
            for v in self.variables
            if v.kind == "W"
            or (v.kind == "L" and v.node <= node)
            or (v.kind in ("A", "O") and v.node < node)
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
            if law.outcome is None:
                out.append((path, mass))
                return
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
            stops = (variable.kind == "C" and value == 0.0) or (
                variable.kind in ("Y", "D") and value == 1.0
            )
            if stops:
                out.append((step, mass * p))
            else:
                grow(index + 1, step, mass * p)

    grow(0, {}, 1.0)
    assert abs(sum(p for _, p in out) - 1.0) < 1e-12
    return out


def columns(law: Law) -> list[str]:
    """The frame's columns, in time order, then ``Y`` on an end-of-study law."""
    return [v.name for v in law.variables] + ([] if law.curve else ["Y"])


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
            for event, second in zip(law.events, law.competing, strict=False):
                # The node of a second-cause event records the first cause as not happening.
                if row[second] == 1.0:
                    row[event] = 0.0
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
        if self.law.eliminated:
            for name in self.law.competing[:node]:
                mask &= self.values[name] == 0.0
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


def mu(
    table: _Table,
    node: int,
    history: Mapping[str, float],
    level: float,
    *,
    horizon: int | None = None,
    cause: str = "Y",
) -> Any:
    r""":math:`\mu_t(h, a)`: the sequential regression with every later node at its reference.

    On a curve law it is the risk of ``cause`` by ``horizon`` (survival) or the mean of the
    outcome at ``horizon`` (repeated), given :math:`H_t = h` at risk.
    """
    law = table.law
    if law.curve:
        assert horizon is not None
        return _curve_mean(table, node, history, level, horizon, cause)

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


def _support_of(values: np.ndarray, mask: np.ndarray) -> list[float]:
    found = values[mask]
    return sorted(float(x) for x in set(found[~np.isnan(found)]))


def _curve_mean(
    table: _Table, node: int, history: Mapping[str, float], level: float, horizon: int, cause: str
) -> Any:
    """The g-formula of a curve law from ``A_node`` on: every later node at its reference.

    Censoring and an eliminated cause are prevented: each is conditioned on not happening, as
    the sequential regressions condition on :math:`C_s = 1`.  Every other variable is drawn
    from its conditional law in the table, as a ratio of sums of the trajectory probabilities.
    """
    law = table.law
    variables = law.variables
    start = next(i for i, v in enumerate(variables) if v.kind == "A" and v.node == node)

    def walk(index: int, mask: np.ndarray) -> Any:
        if index == len(variables):
            return 0.0
        v = variables[index]
        values = table.values[v.name]
        if v.node > horizon:
            return 0.0
        if v.kind == "A":
            fixed = level if v.node == node else law.reference
            return walk(index + 1, mask & (values == fixed))
        if v.kind == "C" or (v.kind == "D" and law.eliminated):
            kept = 1.0 if v.kind == "C" else 0.0
            return walk(index + 1, mask & (values == kept))
        if v.kind == "O" and v.node == horizon:
            return table.mean(values, mask)
        total: Any = 0.0
        for x in _support_of(values, mask):
            cell = mask & (values == x)
            share = table.mass(cell) / table.mass(mask)
            if v.kind in ("Y", "D") and x == 1.0:
                # An absorbing event: the risk of ``cause`` is one if it is this cause.
                total = total + share * (1.0 if _cause_of(v) == cause else 0.0)
            else:
                total = total + share * walk(index + 1, cell)
        return total

    return walk(start, table.matching(history))


def _cause_of(variable: Var) -> str:
    """``"Y"`` or ``"D"``: the cause an absorbing event column belongs to."""
    return "D" if variable.kind == "D" else "Y"


def _curve_history(table: _Table, node: int) -> list[tuple[Path, Any]]:
    r"""The histories at ``node`` of a curve law at risk, censoring before ``node`` prevented.

    Each history's mass is its probability under the prevented law times the probability of
    reaching ``node`` without an event, so the masses sum to the risk set's share: a unit with
    an event before ``node`` carries no history, which is the weight's
    :math:`1\{\text{at risk at } t\}`.  The path holds the prevented values (``C = 1``, an
    eliminated ``D = 0``, ``Y = 0``), so :func:`mu` conditions on them.
    """
    law = table.law
    rows: list[tuple[Path, np.ndarray, Any]] = [({}, np.ones(len(table.probs), dtype=bool), 1.0)]
    for v in law.variables:
        if v.kind == "A" and v.node == node:
            break
        values = table.values[v.name]
        grown: list[tuple[Path, np.ndarray, Any]] = []
        for path, mask, mass in rows:
            if v.kind == "C" or (v.kind == "D" and law.eliminated):
                kept = 1.0 if v.kind == "C" else 0.0
                grown.append(({**path, v.name: kept}, mask & (values == kept), mass))
                continue
            for x in _support_of(values, mask):
                if v.kind in ("Y", "D") and x == 1.0:
                    continue
                cell = mask & (values == x)
                share = table.mass(cell) / table.mass(mask)
                grown.append(({**path, v.name: x}, cell, mass * share))
        rows = grown
    return [(path, mass) for path, _, mass in rows]


def history_law(table: _Table, node: int) -> list[tuple[Path, Any]]:
    """The law of :math:`H_t` with censoring before ``node`` prevented."""
    law = table.law
    if law.curve:
        return _curve_history(table, node)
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


def outcomes(law: Law, node: int) -> list[tuple[str, int | None]]:
    """The ``(cause, horizon)`` slots node ``node`` reports, in the fit's order.

    One ``("Y", None)`` slot on an end-of-study law; on a curve law one per horizon of
    :attr:`Law.horizons` at or after the node, per cause (cause-outer), the second cause only
    when it competes.
    """
    if not law.curve:
        return [("Y", None)]
    causes = ["Y"] if law.eliminated or not law.competing else ["Y", "D"]
    return [(cause, h) for cause in causes for h in law.horizons if h >= node]


def projection(
    law: Law,
    node: int,
    probs: np.ndarray | None = None,
    *,
    weight: Callable[[Path], float] | None = None,
    horizon: int | None = None,
    cause: str = "Y",
) -> Any:
    """:math:`\\beta_t`, ``(p_t, J_t - 1)``: one column per non-reference level.

    On a curve law, of the blip on the risk of ``cause`` by ``horizon``, or on the mean of the
    repeated outcome at ``horizon``; ``None`` is the law's first slot (:func:`outcomes`).
    """
    if law.curve and horizon is None:
        cause, horizon = outcomes(law, node)[0]
    table = _Table(law, probabilities(law) if probs is None else probs)
    weight = law.weight if weight is None else weight
    contrasts = [level for level in law.levels(node) if level != law.reference]
    p = len(law.features[node])
    gram: Any = np.zeros((p, p), dtype=table.probs.dtype)
    moment: Any = np.zeros((p, len(contrasts)), dtype=table.probs.dtype)
    options: dict[str, Any] = {"horizon": horizon, "cause": cause}
    for history, mass in history_law(table, node):
        phi = law.phi(node, history)
        w = weight(history)
        gram = gram + mass * w * np.outer(phi, phi)
        base = mu(table, node, history, law.reference, **options)
        for j, level in enumerate(contrasts):
            moment[:, j] = moment[:, j] + mass * w * phi * (
                mu(table, node, history, level, **options) - base
            )
    return np.linalg.solve(gram, moment)


def projections(law: Law, node: int, probs: np.ndarray | None = None, **options: Any) -> Any:
    """Every slot of :func:`outcomes` side by side: ``(p_t, S (J_t - 1))``, slot-major."""
    return np.hstack(
        [
            projection(law, node, probs, horizon=horizon, cause=cause, **options)
            for cause, horizon in outcomes(law, node)
        ]
    )


def gateaux(
    law: Law,
    node: int,
    point: int,
    *,
    weight: Callable[[Path], float] | None = None,
    base: np.ndarray | None = None,
    step: float = 1e-30,
) -> np.ndarray:
    """The derivative of :func:`projections` toward the point mass at trajectory ``point``."""
    probs = np.asarray(probabilities(law) if base is None else base, dtype=complex)
    mass = np.zeros_like(probs)
    mass[point] = 1.0
    perturbed = (1.0 - 1j * step) * probs + 1j * step * mass
    return np.asarray(np.imag(projections(law, node, perturbed, weight=weight)) / step).ravel(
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
    pre_censoring: bool = False,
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

    def c1(h: Path) -> Distribution:
        return bern(expit(2.0 - 2.0 * h["W"] + 1.5 * h["A1"]))

    def kept(h: Path) -> Distribution:
        del h
        return [(1.0, 1.0)]

    return (
        Var("W", "W", 0, lambda h: bern(0.5)),
        Var("A1", "A", 1, lambda h: bern(expit(-0.3 + 0.6 * h["W"]))),
        Var("C1", "C", 1, c1 if pre_censoring else kept),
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


def law_q() -> Law:
    """Q: P plus informative censoring at node 1, so nodes 2 and 3 run the pre-node stage."""
    return Law("Q", _base(censoring=True, pre_censoring=True), _outcome_p, FEATURES)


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


def law_mk4() -> Law:
    r"""Mk4: four nodes, every conditional Markov of order one, informative censoring at 1-3.

    :math:`L_1 \mid W`; :math:`L_{s+1} \mid (W, L_s, A_s)`; :math:`A_s \mid (W, L_s,
    A_{s-1})`; :math:`C_s \mid (W, L_s, A_s)` for :math:`s \le 3`; :math:`Y \mid (W, L_4,
    A_3, A_4)`.  Node 4 is declared with features :math:`(1, L_1)`, which the order-one window
    at node 3 does not hold.
    """
    variables: list[Var] = [
        Var("W", "W", 0, lambda h: bern(0.5)),
        Var("L1", "L", 1, lambda h: bern(expit(-0.3 + 0.6 * h["W"]))),
    ]

    def covariate(s: int) -> Callable[[Path], Distribution]:
        def law(h: Path) -> Distribution:
            return bern(expit(-2.95 + 3.5 * h[f"L{s - 1}"] + 0.5 * h[f"A{s - 1}"] - 0.2 * h["W"]))

        return law

    def treatment(s: int) -> Callable[[Path], Distribution]:
        def law(h: Path) -> Distribution:
            before = h[f"A{s - 1}"] if s > 1 else 0.0
            return bern(expit(-1.0 + 2.0 * h[f"L{s}"] + 0.5 * before - 0.3 * h["W"]))

        return law

    def retention(s: int) -> Callable[[Path], Distribution]:
        def law(h: Path) -> Distribution:
            return bern(expit(1.5 - 0.8 * h["W"] - 1.5 * h[f"L{s}"] + 2.5 * h[f"A{s}"]))

        return law

    for s in range(1, 5):
        if s > 1:
            variables.append(Var(f"L{s}", "L", s, covariate(s)))
        variables.append(Var(f"A{s}", "A", s, treatment(s)))
        variables.append(Var(f"C{s}", "C", s, retention(s) if s < 4 else (lambda h: [(1.0, 1.0)])))

    def outcome(h: Path) -> float:
        return expit(
            -0.5
            + 0.4 * h["W"]
            + 0.6 * h["L4"]
            + 0.3 * h["A3"]
            + h["A4"] * (-1.0 + 3.0 * h["L4"] + 0.5 * h["W"])
        )

    return Law("Mk4", tuple(variables), outcome, {4: ("intercept", "L1")})


def _with_events(
    base: tuple[Var, ...], events: Mapping[int, Var], after: Mapping[int, Sequence[Var]] = {}
) -> tuple[Var, ...]:
    """``base`` with each node's event inserted after its censoring, and ``after[s]`` before it."""
    out: list[Var] = []
    for v in base:
        out.append(v)
        if v.kind == "C":
            out.extend(after.get(v.node, ()))
            out.append(events[v.node])
    return tuple(out)


def _survival_events() -> dict[int, Var]:
    def y1(h: Path) -> Distribution:
        return bern(expit(-2.0 + 0.5 * h["W"] + 0.4 * h["A1"]))

    def y2(h: Path) -> Distribution:
        return bern(
            expit(
                -1.5
                + 0.4 * h["W"]
                + 0.6 * h["L2"]
                + h["A1"] * (0.3 + 0.5 * h["W"])
                + h["A2"] * (0.4 - 0.9 * h["L2"] + 0.9 * h["W"])
            )
        )

    def y3(h: Path) -> Distribution:
        return bern(
            expit(
                -1.4
                + 0.4 * h["W"]
                + 0.5 * h["L3"]
                + 0.3 * h["A1"]
                + h["A2"] * (0.5 + 0.9 * h["L2"] * h["A1"] - 0.6 * h["L2"] + 1.0 * h["W"])
                + h["A3"] * (0.3 + 0.5 * h["L3"])
            )
        )

    return {1: Var("Y1", "Y", 1, y1), 2: Var("Y2", "Y", 2, y2), 3: Var("Y3", "Y", 3, y3)}


def law_v() -> Law:
    """V: the survival version of P, an absorbing ``Y_s`` after ``C_s``, horizons 2 and 3.

    Censoring at nodes 2 and 3 only, so no node runs the pre-node stage, but an event at node
    1 takes a unit out of node 2's risk set.
    """
    return Law(
        "V",
        _with_events(_base(censoring=True), _survival_events()),
        None,
        {1: FEATURES[1], 2: FEATURES[2]},
        kind="survival",
        horizons=(2, 3),
    )


def law_r(*, pre_censoring: bool = False) -> Law:
    """R: P with a repeated outcome ``Y_s`` after ``C_s``, horizons 2 and 3.

    ``Y1`` is a covariate of the history at node 2, and node 2's features read it.  With
    ``pre_censoring`` (law Rq) node 1 censors as Q's does, so node 2 runs the pre-node stage
    with the repeated ``Y1`` in the history its regressions read.
    """

    def o1(h: Path) -> Distribution:
        return bern(expit(-0.5 + 0.4 * h["W"] + 0.5 * h["A1"]))

    def o2(h: Path) -> Distribution:
        return bern(
            expit(
                -0.4
                + 0.3 * h["W"]
                + 0.5 * h["L2"]
                + 0.6 * h["Y1"]
                + 0.4 * h["A1"]
                + h["A2"] * (0.5 - 0.6 * h["L2"] + 1.2 * h["W"] - 0.8 * h["Y1"])
            )
        )

    def o3(h: Path) -> Distribution:
        return bern(_outcome_p(h) * (0.6 + 0.4 * h["Y2"]))

    events = {1: Var("Y1", "O", 1, o1), 2: Var("Y2", "O", 2, o2), 3: Var("Y3", "O", 3, o3)}
    return Law(
        "Rq" if pre_censoring else "R",
        _with_events(_base(censoring=True, pre_censoring=pre_censoring), events),
        None,
        {1: FEATURES[1], 2: ("intercept", "L2", "Y1")},
        kind="repeated",
        horizons=(2, 3),
    )


def law_el(*, eliminated: bool = True) -> Law:
    r"""El: V's skeleton with Q's node-1 censoring and a second cause ``D_1`` at node 1.

    The order within node 1 is :math:`C_1`, then :math:`D_1`, then :math:`Y_1`, as the
    competing factor :math:`P(D_t = 0 \mid H_t, C_t = 1)` reads it.  Declared in
    ``eliminate=``, the prevented law removes both the censoring and :math:`D_1` before node 2,
    so the pre-node retention at node 1 is their product.  Only node 1 censors or has the
    second cause; the others carry the columns at their one value.  The conditionals are
    ``rows/X99/design_numbers.py``'s ``make_el``; ``A_3`` does not reach ``Y_3``.  With
    ``eliminated=False`` the second cause competes, and the fit reports both causes.
    """

    def a1(h: Path) -> Distribution:
        return bern(expit(-0.3 + 0.6 * h["W"]))

    def c1(h: Path) -> Distribution:
        return bern(expit(2.0 - 2.0 * h["W"] + 1.5 * h["A1"]))

    def d1(h: Path) -> Distribution:
        return bern(expit(-1.6 + 0.8 * h["W"] - 0.9 * h["A1"]))

    def y1(h: Path) -> Distribution:
        return bern(expit(-2.2 + 0.5 * h["W"] + 0.4 * h["A1"]))

    def l2(h: Path) -> Distribution:
        return bern(expit(-0.2 + 0.5 * h["W"] + 0.7 * h["A1"]))

    def a2(h: Path) -> Distribution:
        return bern(expit(-0.4 + 0.8 * h["L2"] + 0.5 * h["A1"] - 0.3 * h["W"]))

    def y2(h: Path) -> Distribution:
        return bern(
            expit(
                -1.4
                + 0.6 * h["L2"]
                + 0.3 * h["A1"]
                + 0.4 * h["W"]
                + h["A2"] * (0.6 - 0.9 * h["L2"] + 0.8 * h["W"])
            )
        )

    def l3(h: Path) -> Distribution:
        return bern(expit(-0.1 + 0.6 * h["L2"] + 0.6 * h["A2"] - 0.3 * h["A1"]))

    def a3(h: Path) -> Distribution:
        return bern(expit(-0.2 + 0.7 * h["L3"] + 0.4 * h["A2"]))

    def y3(h: Path) -> Distribution:
        return bern(expit(-1.6 + 0.5 * h["L3"] + 0.3 * h["A2"] + 0.4 * h["W"]))

    def kept(h: Path) -> Distribution:
        del h
        return [(1.0, 1.0)]

    def later(s: int) -> Callable[[Path], Distribution]:
        # Eliminated, the second cause happens at node 1 only; competing, at every node, so
        # that each cause has events at every horizon.
        def law(h: Path) -> Distribution:
            if eliminated:
                return [(0.0, 1.0)]
            return bern(expit(-2.0 + 0.5 * h["W"] + 0.3 * h[f"A{s}"]))

        return law

    variables = (
        Var("W", "W", 0, lambda h: bern(0.5)),
        Var("A1", "A", 1, a1),
        Var("C1", "C", 1, c1),
        Var("D1", "D", 1, d1),
        Var("Y1", "Y", 1, y1),
        Var("L2", "L", 2, l2),
        Var("A2", "A", 2, a2),
        Var("C2", "C", 2, kept),
        Var("D2", "D", 2, later(2)),
        Var("Y2", "Y", 2, y2),
        Var("L3", "L", 3, l3),
        Var("A3", "A", 3, a3),
        Var("C3", "C", 3, kept),
        Var("D3", "D", 3, later(3)),
        Var("Y3", "Y", 3, y3),
    )
    return Law(
        "El" if eliminated else "Ec",
        variables,
        None,
        {1: FEATURES[1], 2: FEATURES[2]},
        kind="survival",
        eliminated=eliminated,
        horizons=(3,),
    )


def law_el3(*, events_at_two: bool = True) -> Law:
    r"""El3: El declared at node 3, where ``A_3`` reaches ``Y_3``, so the node-3 blip is not zero.

    Stage B then runs over nodes 1 and 2 on a survival outcome, and a unit whose event fell at
    node 1 is dead at node 2, where the targeted and fold values must stay zero.  With
    ``events_at_two=False`` no event falls at node 2 (``Y_2`` is zero), so the only zero
    target of the stage comes from node 1.
    """
    base = law_el()

    def y2(h: Path) -> Distribution:
        del h
        return [(0.0, 1.0)]

    def y3(h: Path) -> Distribution:
        return bern(expit(-1.6 + 0.5 * h["L3"] + 0.4 * h["W"] + h["A3"] * (0.8 - 0.6 * h["L3"])))

    variables = []
    for variable in base.variables:
        if variable.name == "Y2" and not events_at_two:
            variable = replace(variable, law=y2)
        if variable.name == "Y3":
            variable = replace(variable, law=y3)
        variables.append(variable)
    return replace(
        base,
        name="El3" if events_at_two else "El3-none2",
        variables=tuple(variables),
        features={3: FEATURES[3]},
        horizons=(3,),
    )


LAWS: dict[str, Callable[[], Law]] = {
    "P": law_p,
    "P0": law_p0,
    "P2": law_p2,
    "Q": law_q,
    "K": law_k,
    "S": law_s,
    "Mk4": law_mk4,
    "V": law_v,
    "R": law_r,
    "El": law_el,
    "El3": law_el3,
}


def fit_columns(law: Law, *, repeated: Callable[[list[str]], Any] | None = None) -> dict[str, Any]:
    """The column roles of :meth:`BlipProjection.fit` for ``law``'s frame.

    A survival law names one event column per node, a law with a second cause names both
    causes (``eliminate=["D"]`` when it is eliminated), and a repeated law wraps its outcome
    columns in ``repeated``, the caller's ``Repeated`` (this module reads nothing of
    :mod:`cleverly`).
    """
    outcome: Any = "Y"
    if law.kind == "survival":
        outcome = {"Y": law.events, "D": law.competing} if law.competing else law.events
    elif law.kind == "repeated":
        assert repeated is not None, "a repeated law's outcome needs the caller's Repeated"
        outcome = repeated(law.events)
    columns: dict[str, Any] = {
        "outcome": outcome,
        "treatment": law.treatments,
        "baseline": law.baseline,
        "time_varying": law.time_varying,
        "censoring": law.censoring if any(_censors(law)) else None,
    }
    if law.eliminated:
        columns["eliminate"] = ["D"]
    return columns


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


# ---------------------------------------------------------------- the pre-node stage by hand


#: The stage-B margin of the plan, section 2.5: the scale is padded by ``10 * DELTA`` of its
#: width on each side and a scaled initial value is clipped into ``[DELTA, 1 - DELTA]``.
DELTA = 1e-3


def retention(law: Law, node: int, path: Mapping[str, float], *, factor: str = "product") -> float:
    """:math:`P(C_t = 1 \\mid H_t, A_t)` read from the law's own conditional.

    On a law that eliminates its second cause the retention is the product with
    :math:`P(D_t = 0 \\mid H_t, A_t, C_t = 1)`; ``factor`` picks ``"censoring"`` or
    ``"competing"`` alone (mutations M17 and M20).
    """
    variable = next(v for v in law.variables if v.kind == "C" and v.node == node)
    kept = dict(variable.law(dict(path))).get(1.0, 0.0)
    if not law.eliminated:
        return kept
    second = next(v for v in law.variables if v.kind == "D" and v.node == node)
    spared = dict(second.law({**path, variable.name: 1.0})).get(0.0, 0.0)
    return {"product": kept * spared, "censoring": kept, "competing": spared}[factor]


def _support_values(law: Law) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Each column over the support rows, ``nan`` where unreached, and the row probabilities."""
    names = columns(law)
    values = {
        name: np.asarray([path.get(name, np.nan) for path, _ in law.support], dtype=float)
        for name in names
    }
    return values, probabilities(law)


def observed_through(law: Law, node: int) -> np.ndarray:
    """The support rows with :math:`\\bar C_{node} = 1` (every row at ``node = 0``).

    An eliminated cause is part of the censoring: :math:`\\bar C` is then the composite.
    """
    values, _ = _support_values(law)
    mask = np.ones(len(law.support), dtype=bool)
    for name in law.censoring[:node]:
        mask &= values[name] == 1.0
    if law.eliminated:
        for name in law.competing[:node]:
            mask &= values[name] == 0.0
    return mask


def alive_through(law: Law, node: int) -> np.ndarray:
    """The support rows with no event of either cause through ``node`` (``nan`` reads as none)."""
    values, _ = _support_values(law)
    mask = np.ones(len(law.support), dtype=bool)
    if law.kind != "survival":
        return mask
    names = law.events[:node] + ([] if law.eliminated else law.competing[:node])
    for name in names:
        mask &= values[name] != 1.0
    return mask


def stage_columns(law: Law, node: int, *, window: int | None = None) -> list[str]:
    """The columns of :math:`(H_s, A_s)`; with ``window``, the Markov window of that order.

    The window of order ``m`` at node ``s`` keeps the baseline, the covariates of nodes
    ``s - m, ..., s`` and the treatments of nodes ``s - m - 1, ..., s``: the arms that
    precede its covariates, as the package's mechanism design reads them.
    """
    names = [*law.history(node), law.treatments[node - 1]]
    if window is None:
        return names
    return [
        v.name
        for v in law.variables
        if v.name in names
        and (
            v.kind == "W"
            or (v.kind == "L" and v.node >= node - window)
            or (v.kind == "A" and v.node >= node - window - 1)
        )
    ]


def blip_targets(law: Law, node: int) -> np.ndarray:
    """``(N, q)`` :math:`F = (w\\varphi\\gamma, \\mathrm{vech}(w\\varphi\\varphi^\\top))` per row.

    ``nan`` on a row not observed through ``node - 1``.  The blip is the law's own, so this is
    the stage-B target of a fit whose stage A is exact.  On a curve law the :math:`b` blocks
    run over the slots of :func:`outcomes`, slot-major, and a row observed through
    ``node - 1`` whose unit had an event is zero: the weight carries
    :math:`1\\{\\text{at risk at } t\\}`.
    """
    table = _Table(law, probabilities(law))
    values = table.values
    contrasts = [level for level in law.levels(node) if level != law.reference]
    slots = outcomes(law, node)
    p = len(law.features[node])
    upper = np.triu_indices(p)
    reached = table.observed_through(node - 1)
    alive = alive_through(law, node - 1)
    risk = reached & alive
    names = law.history(node)
    # The prevented values a history at the node holds, for the curve law's regressions.
    held: dict[str, float] = {}
    if law.curve:
        for v in law.variables:
            if v.node < node and v.kind == "C":
                held[v.name] = 1.0
            elif v.node < node and v.kind in ("Y", "D"):
                held[v.name] = 0.0
    out = np.full((len(law.support), p * len(contrasts) * len(slots) + len(upper[0])), np.nan)
    out[reached & ~alive] = 0.0
    cache: dict[tuple[float, ...], np.ndarray] = {}
    for row in np.flatnonzero(risk):
        key = tuple(float(values[name][row]) for name in names)
        if key not in cache:
            history = {**dict(zip(names, key, strict=True)), **held}
            phi = law.phi(node, history)
            w = law.weight(history)
            blocks = []
            for cause, horizon in slots:
                options: dict[str, Any] = {"horizon": horizon, "cause": cause}
                base = mu(table, node, history, law.reference, **options)
                blocks.extend(
                    w * phi * float(np.real(mu(table, node, history, level, **options) - base))
                    for level in contrasts
                )
            blocks.append((w * np.outer(phi, phi))[upper])
            cache[key] = np.concatenate(blocks)
        out[row] = cache[key]
    return out


def saturated(law: Law, cols: Sequence[str]) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """A regression on ``cols`` by weighted group means: exact in the law's cells."""
    values, probs = _support_values(law)
    keys = np.column_stack([np.nan_to_num(values[c], nan=-1.0) for c in cols])

    def regress(target: np.ndarray, fitted: np.ndarray) -> np.ndarray:
        out = np.full(target.shape, np.nan)
        groups: dict[tuple[float, ...], list[int]] = {}
        for row in range(len(probs)):
            groups.setdefault(tuple(keys[row]), []).append(row)
        for rows in groups.values():
            index = np.asarray(rows)
            used = index[fitted[index]]
            if used.size == 0:
                continue
            mean = probs[used] @ target[used] / probs[used].sum()
            out[index] = mean
        return out

    return regress


def linear(law: Law, cols: Sequence[str]) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """A main-terms weighted least-squares regression on ``cols``, with an intercept."""
    values, probs = _support_values(law)
    design = np.column_stack(
        [np.ones(len(probs)), *(np.nan_to_num(values[c], nan=0.0) for c in cols)]
    )

    def regress(target: np.ndarray, fitted: np.ndarray) -> np.ndarray:
        x, y, p = design[fitted], target[fitted], probs[fitted]
        coef = np.linalg.solve(x.T @ (p[:, None] * x), x.T @ (p[:, None] * y))
        return design @ coef

    return regress


def logistic_retention(law: Law, node: int, cols: Sequence[str]) -> np.ndarray:
    """``(N,)`` a main-terms logistic fit of :math:`C_{node}` on ``cols``, by Newton's method.

    Fitted among the rows observed through ``node - 1``, with the row probabilities as
    weights, and evaluated on every row (``nan`` where a column is unreached).
    """
    values, probs = _support_values(law)
    fitted = observed_through(law, node - 1)
    design = np.column_stack([np.ones(len(probs)), *(values[c] for c in cols)])
    x, y, p = design[fitted], values[law.censoring[node - 1]][fitted], probs[fitted]
    coef = np.zeros(x.shape[1])
    for _ in range(100):
        mean = 1.0 / (1.0 + np.exp(-(x @ coef)))
        gradient = x.T @ (p * (y - mean))
        hessian = x.T @ ((p * mean * (1.0 - mean))[:, None] * x)
        step = np.linalg.solve(hessian, gradient)
        coef = coef + step
        if np.max(np.abs(step)) < 1e-15:
            break
    return 1.0 / (1.0 + np.exp(-(design @ coef)))


def true_retention(law: Law, node: int, *, factor: str = "product") -> np.ndarray:
    """``(N,)`` :math:`\\pi_{node}(H_s, A_s)` on every row that reached the node (``nan`` else)."""
    out = np.full(len(law.support), np.nan)
    reached = observed_through(law, node - 1) & alive_through(law, node - 1)
    for row, (path, _) in enumerate(law.support):
        if reached[row]:
            out[row] = retention(law, node, path, factor=factor)
    return out


def _vech_matrix(vector: np.ndarray, p: int) -> np.ndarray:
    matrix = np.zeros((p, p))
    matrix[np.triu_indices(p)] = vector
    return matrix + matrix.T - np.diag(np.diag(matrix))


def _beta(means: np.ndarray, p: int, levels: int) -> np.ndarray:
    """``(p, levels)`` coefficients from the means of :math:`F`."""
    gram = _vech_matrix(means[p * levels :], p)
    return np.linalg.solve(gram, means[: p * levels].reshape(levels, p).T)


def _brentq(function: Callable[[float], float], low: float, high: float) -> float:
    from scipy.optimize import brentq

    return float(brentq(function, low, high, xtol=1e-15, rtol=4 * np.finfo(float).eps))


@dataclass(frozen=True)
class PrefixRun:
    """The pre-node stage of :func:`prefix_stage`: its coefficients and its curve."""

    beta: np.ndarray
    means: np.ndarray
    curve: np.ndarray
    targeted: dict[int, np.ndarray]


def prefix_stage(
    law: Law,
    node: int,
    *,
    regressions: Mapping[int, Callable[[np.ndarray, np.ndarray], np.ndarray]],
    factors: Mapping[int, np.ndarray],
    padding: float = 10.0 * DELTA,
    previous: bool = False,
    target: np.ndarray | None = None,
) -> PrefixRun:
    """The stage-B TMLE of the plan, section 2.5, on the law's rows, with exact stage A.

    ``regressions[s]`` is the initial regression of node ``s``, ``factors[s]`` the fitted
    retention at node ``s``.  The initial fits regress :math:`F` down without targeting; the
    targeting at node ``s`` solves, per component, one logistic fluctuation of the scaled
    initial on the rows observed after ``s``, loss weight :math:`1/\\hat{\\bar\\pi}_s`, or
    :math:`1/\\hat{\\bar\\pi}_{s-1}` with ``previous`` (mutation M15).  ``padding`` widens the
    scale by that share of each component's width on each side.  On a survival law a unit
    whose event fell at node ``s`` is observed after ``s`` with :math:`R_{s+1} = 0`, and one
    whose event fell before is zero at every later node.
    """
    F = blip_targets(law, node) if target is None else target

    def dead(s: int) -> np.ndarray:
        return observed_through(law, s) & ~alive_through(law, s)

    def reached(s: int) -> np.ndarray:
        return observed_through(law, s) & alive_through(law, s)

    _, probs = _support_values(law)
    risk = observed_through(law, node - 1)
    lower, upper = np.nanmin(F[risk], axis=0), np.nanmax(F[risk], axis=0)
    width = np.maximum(upper - lower, 1e-12)
    lower, upper = lower - padding * width, upper + padding * width
    span = upper - lower
    constant = np.nanmax(F[risk], axis=0) - np.nanmin(F[risk], axis=0) <= 1e-12
    cumulative = {0: np.ones(len(probs))}
    for s in range(1, node):
        cumulative[s] = cumulative[s - 1] * np.nan_to_num(factors[s], nan=1.0)
    initial: dict[int, np.ndarray] = {node: F}
    for s in range(node - 1, 0, -1):
        fitted = observed_through(law, s) & alive_through(law, s - 1)
        initial[s + 1] = np.where(dead(s)[:, None], 0.0, initial[s + 1])
        scaled = np.clip((initial[s + 1] - lower) / span, 0.0, 1.0)
        scaled = np.where(fitted[:, None], scaled, 0.0)
        initial[s] = lower + span * regressions[s](scaled, fitted)
    targeted: dict[int, np.ndarray] = {node: F}
    for s in range(node - 1, 0, -1):
        fitted = observed_through(law, s) & alive_through(law, s - 1)
        here = reached(s - 1)
        targeted[s + 1] = np.where(dead(s)[:, None], 0.0, targeted[s + 1])
        weight = probs / cumulative[s - 1 if previous else s]
        start = np.clip((initial[s] - lower) / span, DELTA, 1.0 - DELTA)
        logit = np.log(start / (1.0 - start))
        out = np.full(F.shape, np.nan)
        for j in range(F.shape[1]):
            if constant[j]:
                out[here, j] = F[risk, j][0]
                continue
            goal = (targeted[s + 1][:, j] - lower[j]) / span[j]

            def score(
                epsilon: float,
                j: int = j,
                goal: np.ndarray = goal,
                logit: np.ndarray = logit,
                fitted: np.ndarray = fitted,
                weight: np.ndarray = weight,
            ) -> float:
                moved = 1.0 / (1.0 + np.exp(-(logit[:, j] + epsilon)))
                return float(np.sum(np.where(fitted, weight * (goal - moved), 0.0)))

            epsilon = _brentq(score, -30.0, 30.0)
            moved = 1.0 / (1.0 + np.exp(-(logit[:, j] + epsilon)))
            out[here, j] = lower[j] + span[j] * moved[here]
        targeted[s] = out
    means = probs @ targeted[1]
    curve = targeted[1] - means
    for s in range(1, node):
        fitted = observed_through(law, s) & alive_through(law, s - 1)
        residual = np.where(fitted[:, None], targeted[s + 1] - targeted[s], 0.0)
        curve = curve + np.nan_to_num(residual) / cumulative[s][:, None]
    p = len(law.features[node])
    levels = (len(law.levels(node)) - 1) * len(outcomes(law, node))
    return PrefixRun(_beta(means, p, levels), means, curve, targeted)


def prefix_curve_gap(law: Law, node: int, run: PrefixRun, reference: PrefixRun) -> float:
    """The largest gap between the two runs' curves of the coefficients, at a support point.

    Both runs share stage A, so their coefficient curves differ by
    :math:`M^{-1}\\{D_{pre}(F_\\beta)\\}` evaluated on the two stage-B targets.
    """
    p = len(law.features[node])
    levels = (len(law.levels(node)) - 1) * len(outcomes(law, node))
    beta = reference.beta
    gram = _vech_matrix(reference.means[p * levels :], p)

    def coefficient_curve(curve: np.ndarray) -> np.ndarray:
        spread = np.stack([_vech_matrix(row, p) for row in curve[:, p * levels :]])
        blocks = [curve[:, l * p : (l + 1) * p] - spread @ beta[:, l] for l in range(levels)]
        return np.linalg.solve(gram, np.hstack(blocks).T).T

    return float(np.max(np.abs(coefficient_curve(run.curve) - coefficient_curve(reference.curve))))


def complete_case_projection(law: Law, node: int) -> np.ndarray:
    """``(p, J - 1)``: the projection over the histories of the units observed at ``node``.

    Mutation M9: the means of :math:`F` over the rows observed through ``node - 1``, with no
    inverse retention, which projects over the observed rather than the prevented law.
    """
    F = blip_targets(law, node)
    _, probs = _support_values(law)
    risk = observed_through(law, node - 1)
    means = probs[risk] @ F[risk] / probs[risk].sum()
    return _beta(means, len(law.features[node]), len(law.levels(node)) - 1)


def m14_gap(law: Law, node: int, *, shift: float = 0.3, slope: float = 0.4) -> tuple[Any, Any]:
    r"""Stage A with a node-:math:`K` initial off by ``logit + shift + slope * W``.

    For a law with :math:`K = node + 1` and binary nodes.  Each cell's fluctuation at node
    :math:`K` moves the initial along :math:`\varphi_t` and solves its expected score over the
    histories at node ``node`` with loss weight :math:`w\kappa` (the shipped stage A) or
    :math:`w` (mutation M14), the histories under the observed law.  The node-``node``
    regression is then exact in the targeted values and its fluctuation is zero, and the
    exact stage B averages :math:`w\varphi(\bar Q^{*1} - \bar Q^{*0})` over the prevented
    law.  Returns the errors of the two, ``(p, 1)`` each.
    """
    from scipy.optimize import fsolve

    assert law.n_nodes == node + 1
    table = _Table(law, probabilities(law))
    prevented = history_law(table, node)
    later, treatment, censoring = _node_names(law, node)
    last = law.treatments[node]
    last_censoring = law.censoring[node]
    beta = np.asarray(projection(law, node)).real

    def kappa(history: Path) -> float:
        out = 1.0
        for s in range(1, node):
            out *= retention(law, s, history)
        return 1.0 / out

    def cells(history: Path, level: float) -> list[tuple[float, float]]:
        fixed = {**history, treatment: level}
        mask = table.matching(fixed)
        if censoring is not None:
            mask &= table.values[censoring] == 1.0
        out = []
        for key in sorted(set(table.values[later[0]][mask])):
            cell = mask & table.matching({later[0]: key})
            share = float(np.real(table.mass(cell) / table.mass(mask)))
            final = cell & table.matching({last: law.reference})
            final &= table.values[last_censoring] == 1.0
            out.append((share, float(np.real(table.mean(table.values["Y"], final)))))
        return out

    def shifted(q: float, history: Path, epsilon: np.ndarray) -> float:
        offset = np.log(q / (1.0 - q)) + shift + slope * history["W"]
        return float(1.0 / (1.0 + np.exp(-(offset + epsilon @ law.phi(node, history)))))

    data = [
        (history, float(np.real(mass)), {c: cells(history, c) for c in (0.0, 1.0)})
        for history, mass in prevented
    ]
    errors = []
    for weighted in (True, False):

        def solve(level: float, weighted: bool = weighted) -> np.ndarray:
            def equations(epsilon: np.ndarray) -> np.ndarray:
                total = np.zeros(len(law.features[node]))
                for history, mass, by_level in data:
                    observed = mass / kappa(history)
                    loss = law.weight(history) * (kappa(history) if weighted else 1.0)
                    residual = sum(
                        share * (q - shifted(q, history, epsilon)) for share, q in by_level[level]
                    )
                    total = total + observed * loss * law.phi(node, history) * residual
                return total

            epsilon = fsolve(equations, np.zeros(len(law.features[node])), xtol=1e-12)
            assert np.max(np.abs(equations(epsilon))) < 1e-13
            return np.asarray(epsilon)

        epsilons = {level: solve(level) for level in (0.0, 1.0)}
        gram = np.zeros((len(law.features[node]),) * 2)
        moment = np.zeros(len(law.features[node]))
        for history, mass, by_level in data:
            phi = law.phi(node, history)
            w = law.weight(history)
            value = {
                level: sum(
                    share * shifted(q, history, epsilons[level]) for share, q in by_level[level]
                )
                for level in (0.0, 1.0)
            }
            gram = gram + mass * w * np.outer(phi, phi)
            moment = moment + mass * w * phi * (value[1.0] - value[0.0])
        errors.append(np.linalg.solve(gram, moment)[:, None] - beta)
    return errors[0], errors[1]


def window_retention(law: Law, node: int, *, window: int = 1) -> np.ndarray:
    """``(N,)`` the wrong retention of B19: main-terms logistic on the window without :math:`A_s`."""
    cols = [c for c in stage_columns(law, node, window=window) if c != law.treatments[node - 1]]
    return logistic_retention(law, node, cols)


def mk4_gaps(law: Law, node: int = 4) -> dict[str, Any]:
    """B19 and M16 on a Markov law: the windowed and the unwindowed stage B.

    ``"windowed, wrong pi"`` is the B1 gap of the windowed stage B under the wrong retention
    of :func:`window_retention`; ``"unwindowed, wrong pi"`` the same for the shipped stage B;
    ``"windowed, oracle pi"`` the B1 gap of the windowed stage B at the true retention, zero by
    double robustness; ``"curve"`` the largest gap between the windowed and the exact stage
    B's coefficient curves at the true retention, a support point at a time.
    """
    truth = np.asarray(projection(law, node)).real
    right = {s: true_retention(law, s) for s in range(1, node)}
    wrong = {s: window_retention(law, s) for s in range(1, node)}
    full = {s: saturated(law, stage_columns(law, s)) for s in range(1, node)}
    windowed = {s: saturated(law, stage_columns(law, s, window=1)) for s in range(1, node)}
    exact = prefix_stage(law, node, regressions=full, factors=right)
    oracle = prefix_stage(law, node, regressions=windowed, factors=right)
    return {
        "unwindowed, oracle pi": exact.beta - truth,
        "windowed, oracle pi": oracle.beta - truth,
        "windowed, wrong pi": prefix_stage(law, node, regressions=windowed, factors=wrong).beta
        - truth,
        "unwindowed, wrong pi": prefix_stage(law, node, regressions=full, factors=wrong).beta
        - truth,
        "curve": prefix_curve_gap(law, node, oracle, exact),
    }


def el_gaps(law: Law, node: int = 2) -> dict[str, tuple[np.ndarray, float]]:
    """M17 and M20 on El: stage B with one retention factor in place of the product.

    Per factor (``"product"``, ``"censoring"`` alone for M17, ``"competing"`` alone for M20),
    the B1 error under branch (ii), main-terms linear stage-B regressions on ``(1, W, A1)``,
    and the largest gap at a support point between the pre-node coefficient curve at oracle
    regressions and the exact one.  The product gives ``(0, 0)``.
    """
    truth = np.asarray(projections(law, node)).real
    right = {s: true_retention(law, s) for s in range(1, node)}
    full = {s: saturated(law, stage_columns(law, s)) for s in range(1, node)}
    main = {s: linear(law, stage_columns(law, s)) for s in range(1, node)}
    exact = prefix_stage(law, node, regressions=full, factors=right)
    out: dict[str, tuple[np.ndarray, float]] = {}
    for factor in ("product", "censoring", "competing"):
        factors = {s: true_retention(law, s, factor=factor) for s in range(1, node)}
        run = prefix_stage(law, node, regressions=main, factors=factors)
        oracle = prefix_stage(law, node, regressions=full, factors=factors)
        out[factor] = (run.beta - truth, prefix_curve_gap(law, node, oracle, exact))
    return out
