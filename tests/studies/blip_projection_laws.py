r"""The laws of study ``blip-projection`` (X99 plan rev 6.6, section 5.2), their truths and draws.

Every law but N is a finite law of :mod:`tests.discrete_law_blip`, which computes its blip
projection, its efficient influence curve (a complex-step Gateaux derivative) and its
structural nested mean limit by enumeration and reads nothing of :mod:`cleverly`.  This module
adds what the study needs on top:

- the study's version of each law (:func:`law`): law V is the plan's "risk at node 3", so its
  fit declares the one horizon 3 rather than the unit tests' horizons 2 and 3;
- law N (:class:`LawN`), the learned law: a continuous :math:`W_1 \sim U(-1, 1)` beside a
  binary :math:`W_2`, two nodes and informative censoring at node 1, with its truths by
  Gauss-Legendre quadrature over :math:`W_1` (200 points) and exact enumeration of the binary
  columns;
- a sampler for each law (:func:`draw`): a finite law draws ``n`` trajectories from its support
  with their probabilities, which is exact; law N draws column by column;
- the truth of every reported coefficient (:func:`truths`), keyed by the name
  :class:`~cleverly.longitudinal.BlipProjection` reports it under;
- the design numbers of the control cells that the enumeration module does not compute: the
  node-2 curve of law P with the later-node term dropped (C-later, ``design_numbers.eif2``) and
  the limit of stage-A regressions on the features alone (C-V, ``design_numbers.cv_bias``),
  both ported from ``rows/X99/design_numbers.py`` and pinned against the enumeration module by
  the design test.

Nothing here reads :mod:`cleverly`.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from tests import discrete_law_blip as finite

#: The finite laws the study reads, by the plan's name.
FINITE: dict[str, Callable[[], finite.Law]] = {
    "P": finite.law_p,
    "P0": finite.law_p0,
    "Q": finite.law_q,
    "K": finite.law_k,
    "S": finite.law_s,
    "V": lambda: replace(finite.law_v(), horizons=(3,)),
}

#: The Gauss-Legendre points of law N's quadrature over :math:`W_1`.
QUADRATURE_POINTS = 200

PREFIX = "blip_projection"


@functools.cache
def law(name: str) -> finite.Law:
    """The finite law ``name`` as the study fits it (cached: the support is enumerated once)."""
    return FINITE[name]()


def estimand(treatment: str, level: float, feature: str, horizon: int | None = None) -> str:
    """The name :class:`~cleverly.longitudinal.BlipProjection` reports a coefficient under."""
    at = "" if horizon is None else f" @ t={horizon}"
    return f"{PREFIX}[{treatment}:{level!r}:{feature}{at}]"


def finite_names(name: str, nodes: tuple[int, ...] | None = None) -> list[str]:
    """Every coefficient name of finite law ``name`` at ``nodes`` (all declared by default)."""
    source = law(name)
    out: list[str] = []
    for node in sorted(source.features if nodes is None else nodes):
        treatment = source.treatments[node - 1]
        levels = [level for level in source.levels(node) if level != source.reference]
        for _cause, horizon in finite.outcomes(source, node):
            for level in levels:
                out.extend(
                    estimand(treatment, level, feature, horizon)
                    for feature in source.features[node]
                )
    return out


def finite_truths(name: str, nodes: tuple[int, ...] | None = None) -> dict[str, float]:
    """The enumerated coefficient of every name of :func:`finite_names`."""
    source = law(name)
    values: list[float] = []
    for node in sorted(source.features if nodes is None else nodes):
        values.extend(np.asarray(finite.projections(source, node)).real.ravel(order="F"))
    return dict(zip(finite_names(name, nodes), values, strict=True))


# ----------------------------------------------------------------------------------- law N


def _expit(x: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass(frozen=True)
class LawN:
    r"""Law N: :math:`W_1 \sim U(-1, 1)`, :math:`W_2 \sim` Bernoulli(0.5), two binary nodes.

    The conditionals (logistic; the plan fixes their form, this module their numbers):

    - :math:`A_1 \mid W`: :math:`-0.3 + 0.6W_2 + 0.5W_1`;
    - :math:`C_1 \mid W, A_1`: :math:`2 - 1.5W_2 + 1.5A_1 - W_1^2` (the plan's, about 80%
      retained), so node 2 runs the pre-node stage;
    - :math:`L_2 \mid W, A_1`: :math:`-0.2 + 0.5W_2 + 0.7A_1 + 0.4W_1`;
    - :math:`A_2 \mid W, A_1, L_2`: :math:`-0.4 + 0.8L_2 + 0.5A_1 - 0.3W_2 + 0.5\sin(\pi W_1)
      + 0.6W_1^2`;
    - :math:`C_2 \mid W, L_2, A_2`: :math:`2.2 - 0.6L_2 - 0.4A_2 + 0.3W_1`, censoring at the
      last node, which moves no truth;
    - :math:`Y \mid W, A_1, L_2, A_2`: :math:`-0.6 + 0.5W_2 + 0.4W_1^2 + A_1(0.4 + 0.8W_2) +
      A_2(0.5 - 0.6L_2 + 0.9L_2A_1 + 0.8W_2 + \sin(\pi W_1))`.

    The node-2 blip reads :math:`\sin(\pi W_1)`, which no feature holds, so the stage-B
    target :math:`F` does too.  Features: node 1 :math:`(1, W_2)`, node 2 :math:`(1, L_2,
    A_1)`; weight :math:`w = 1 + 0.5W_2` at both nodes.
    """

    name: str = "N"
    features: tuple[tuple[str, ...], ...] = (("intercept", "W2"), ("intercept", "L2", "A1"))
    treatments: tuple[str, ...] = ("A1", "A2")
    baseline: tuple[str, ...] = ("W1", "W2")
    time_varying: tuple[tuple[str, ...], ...] = ((), ("L2",))
    censoring: tuple[str, ...] = ("C1", "C2")

    # The conditionals, vectorized; each returns P(variable = 1 | ...).
    @staticmethod
    def a1(w1: Any, w2: Any) -> Any:
        return _expit(-0.3 + 0.6 * w2 + 0.5 * w1)

    @staticmethod
    def c1(w1: Any, w2: Any, a1: Any) -> Any:
        return _expit(2.0 - 1.5 * w2 + 1.5 * a1 - w1**2)

    @staticmethod
    def l2(w1: Any, w2: Any, a1: Any) -> Any:
        return _expit(-0.2 + 0.5 * w2 + 0.7 * a1 + 0.4 * w1)

    @staticmethod
    def a2(w1: Any, w2: Any, a1: Any, l2: Any) -> Any:
        return _expit(
            -0.4 + 0.8 * l2 + 0.5 * a1 - 0.3 * w2 + 0.5 * np.sin(np.pi * w1) + 0.6 * w1**2
        )

    @staticmethod
    def c2(w1: Any, w2: Any, l2: Any, a2: Any) -> Any:
        del w2
        return _expit(2.2 - 0.6 * l2 - 0.4 * a2 + 0.3 * w1)

    @staticmethod
    def y(w1: Any, w2: Any, a1: Any, l2: Any, a2: Any) -> Any:
        return _expit(
            -0.6
            + 0.5 * w2
            + 0.4 * w1**2
            + a1 * (0.4 + 0.8 * w2)
            + a2 * (0.5 - 0.6 * l2 + 0.9 * l2 * a1 + 0.8 * w2 + np.sin(np.pi * w1))
        )

    @staticmethod
    def weight(w2: Any) -> Any:
        return 1.0 + 0.5 * w2

    def draw(self, n: int, seed: int) -> pd.DataFrame:
        """``n`` units; a censored unit's later columns are ``nan``."""
        rng = np.random.default_rng(seed)
        w1 = rng.uniform(-1.0, 1.0, n)
        w2 = rng.binomial(1, 0.5, n).astype(float)
        a1 = rng.binomial(1, self.a1(w1, w2)).astype(float)
        c1 = rng.binomial(1, self.c1(w1, w2, a1)).astype(float)
        l2 = rng.binomial(1, self.l2(w1, w2, a1)).astype(float)
        a2 = rng.binomial(1, self.a2(w1, w2, a1, l2)).astype(float)
        c2 = rng.binomial(1, self.c2(w1, w2, l2, a2)).astype(float)
        y = rng.binomial(1, self.y(w1, w2, a1, l2, a2)).astype(float)
        gone1 = c1 == 0.0
        for column in (l2, a2, c2, y):
            column[gone1] = np.nan
        y[c2 == 0.0] = np.nan
        return pd.DataFrame(
            {"W1": w1, "W2": w2, "A1": a1, "C1": c1, "L2": l2, "A2": a2, "C2": c2, "Y": y}
        )

    def projections(self, points: int = QUADRATURE_POINTS) -> dict[int, np.ndarray]:
        r""":math:`\beta_1` and :math:`\beta_2`, by Gauss-Legendre over :math:`W_1`.

        The law of :math:`H_t` with censoring before :math:`t` prevented is the natural law of
        the history, because no censoring indicator enters a later conditional.
        """
        x, wq = np.polynomial.legendre.leggauss(points)
        mass_w1 = wq / 2.0
        out: dict[int, np.ndarray] = {}
        # Node 2: H_2 = (W1, W2, A1, L2).
        gram = np.zeros((3, 3))
        moment = np.zeros(3)
        for w2, a1, l2 in itertools.product((0.0, 1.0), repeat=3):
            pa = self.a1(x, w2) if a1 else 1.0 - self.a1(x, w2)
            pl = self.l2(x, w2, a1) if l2 else 1.0 - self.l2(x, w2, a1)
            mass = mass_w1 * 0.5 * pa * pl * self.weight(w2)
            gamma = self.y(x, w2, a1, l2, 1.0) - self.y(x, w2, a1, l2, 0.0)
            phi = np.array([1.0, l2, a1])
            gram += mass.sum() * np.outer(phi, phi)
            moment += phi * float(mass @ gamma)
        out[2] = np.linalg.solve(gram, moment)
        # Node 1: H_1 = (W1, W2); mu_1 holds node 2 at its reference.
        gram = np.zeros((2, 2))
        moment = np.zeros(2)
        for w2 in (0.0, 1.0):

            def mu1(a1: float, w2: float = w2) -> Any:
                p = self.l2(x, w2, a1)
                return p * self.y(x, w2, a1, 1.0, 0.0) + (1.0 - p) * self.y(x, w2, a1, 0.0, 0.0)

            mass = mass_w1 * 0.5 * self.weight(w2)
            phi = np.array([1.0, w2])
            gram += mass.sum() * np.outer(phi, phi)
            moment += phi * float(mass @ (mu1(1.0) - mu1(0.0)))
        out[1] = np.linalg.solve(gram, moment)
        return out

    def names(self) -> list[str]:
        return [
            estimand(self.treatments[node - 1], 1.0, feature)
            for node in (1, 2)
            for feature in self.features[node - 1]
        ]

    def truths(self, points: int = QUADRATURE_POINTS) -> dict[str, float]:
        beta = self.projections(points)
        return dict(zip(self.names(), [*beta[1], *beta[2]], strict=True))

    def fit_columns(self) -> dict[str, Any]:
        return {
            "outcome": "Y",
            "treatment": list(self.treatments),
            "baseline": list(self.baseline),
            "time_varying": [list(names) for names in self.time_varying],
            "censoring": list(self.censoring),
        }

    def frame_features(self) -> dict[int, list[str]]:
        return {
            node: [f for f in names if f != "intercept"]
            for node, names in enumerate(self.features, 1)
        }

    def weights(self, node: int, frame: Any) -> np.ndarray:
        """The projection weight as ``BlipProjection(weights=)`` reads it."""
        del node
        return np.asarray(self.weight(np.asarray(frame["W2"], dtype=float)), dtype=float)


LAW_N = LawN()


# ----------------------------------------------------------------------------------- draws


@functools.cache
def _support_frame(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    table = finite.frame(law(name))
    probs = table["p"].to_numpy(dtype=float)
    return table.drop(columns=["p", "fold"]), probs / probs.sum()


def draw(name: str, n: int, seed: int) -> pd.DataFrame:
    """``n`` units of law ``name``, drawn with ``seed``.

    A finite law draws ``n`` trajectories from its observed support with their probabilities,
    so a sample is exactly a draw of the law; law N draws column by column.
    """
    if name == "N":
        return LAW_N.draw(n, seed)
    support, probs = _support_frame(name)
    rows = np.random.default_rng(seed).choice(len(probs), size=n, p=probs)
    return support.iloc[rows].reset_index(drop=True)


def truths(name: str, nodes: tuple[int, ...] | None = None) -> dict[str, float]:
    """The truth of every coefficient of law ``name`` at ``nodes``."""
    if name == "N":
        every = LAW_N.truths()
        if nodes is None:
            return every
        keep = {f"A{node}" for node in nodes}
        return {k: v for k, v in every.items() if k.split("[")[1].split(":")[0] in keep}
    return finite_truths(name, nodes)


@functools.cache
def efficient_sd(name: str, node: int) -> np.ndarray:
    """The SD of each node-``node`` coefficient's efficient influence curve (finite laws)."""
    source = law(name)
    curve = np.real(finite.eif(source, node))
    probs = finite.probabilities(source)
    mean = probs @ curve
    return np.sqrt(probs @ (curve - mean) ** 2)


def structural_truths(name: str, node: int) -> dict[str, float]:
    """The g-estimation limit of ``StructuralNestedMean`` at ``node``, under its own names."""
    source = law(name)
    limit = finite.structural_limit(source)[node].ravel(order="F")
    treatment = source.treatments[node - 1]
    return {
        f"blip[{treatment}:1.0:{feature}]": float(value)
        for feature, value in zip(source.features[node], limit, strict=True)
    }


# ---------------------------------------------------------------- control design numbers


def _one(source: finite.Law, name: str, path: Mapping[str, float]) -> float:
    variable = next(v for v in source.variables if v.name == name)
    return float(dict(variable.law(dict(path))).get(1.0, 0.0))


def _bern(p: float, x: float) -> float:
    return p if x == 1.0 else 1.0 - p


def node2_curve(name: str = "P", *, drop_later: bool = False) -> np.ndarray:
    r"""``(N_support, 3)``: the node-2 influence curve of law ``name`` at every trajectory.

    ``design_numbers.eif2`` ported to this law: the curve of section 2.4 for a three-node
    end-of-study law with no censoring before node 2, with ``drop_later`` removing the node-3
    term (mutation M4, control C-later).  The full curve equals :func:`finite.eif` (the design
    test pins it), so the dropped one reads the same law.
    """
    source = law(name)
    assert not any(path.get("C1") == 0.0 for path, _ in source.support)
    table = finite._Table(source, finite.probabilities(source))
    beta = np.asarray(finite.projection(source, 2)).real[:, 0]
    gram = np.zeros((3, 3))
    for history, mass in finite.history_law(table, 2):
        phi = source.phi(2, history)
        gram += float(np.real(mass)) * source.weight(history) * np.outer(phi, phi)
    inverse = np.linalg.inv(gram)

    @functools.cache
    def mu2(w: float, a1: float, l2: float, a: float) -> float:
        h = {"W": w, "A1": a1, "L2": l2}
        return float(np.real(finite.mu(table, 2, h, a)))

    out: list[str] = []
    for path, _ in source.support:
        w, a1, l2 = path["W"], path["A1"], path["L2"]
        h = {"W": w, "A1": a1, "L2": l2}
        phi = source.phi(2, h)
        wt = source.weight(h)
        d = wt * phi * (mu2(w, a1, l2, 1.0) - mu2(w, a1, l2, 0.0) - phi @ beta)
        a = path["A2"]
        sign = 1.0 if a == 1.0 else -1.0
        g2 = _bern(_one(source, "A2", h), a)
        c2 = _one(source, "C2", {**h, "A2": a})
        if path["C2"] == 1.0:
            l3 = path["L3"]
            h3 = {**h, "A2": a, "L3": l3}
            q3 = _one_outcome(source, {**h3, "A3": 0.0})
            d = d + sign * wt * phi * (q3 - mu2(w, a1, l2, a)) / (g2 * c2)
            if not drop_later and path["A3"] == 0.0 and path["C3"] == 1.0:
                g3 = _bern(_one(source, "A3", h3), 0.0)
                c3 = _one(source, "C3", {**h3, "A3": 0.0})
                d = d + sign * wt * phi * (path["Y"] - q3) / (g2 * c2 * g3 * c3)
        out.append(inverse @ d)
    return np.asarray(out)


def _one_outcome(source: finite.Law, path: Mapping[str, float]) -> float:
    assert source.outcome is not None
    return float(source.outcome(dict(path)))


def curve_sd(curve: np.ndarray, name: str = "P") -> np.ndarray:
    """The SD of each column of a curve over the trajectories of finite law ``name``."""
    probs = finite.probabilities(law(name))
    mean = probs @ curve
    return np.sqrt(probs @ (curve - mean) ** 2)


def features_only_bias(name: str = "P") -> np.ndarray:
    r"""C-V's limit less the truth at node 2: stage A regresses on :math:`(L_2, A_1)` only.

    ``design_numbers.cv_bias``: the node-3 regression and the node-2 pseudo-outcome read the
    features and the later nodes but not :math:`W`, so :math:`\mu_2` is replaced by its
    average over :math:`W` within :math:`(L_2, A_1)` among the observed.
    """
    source = law(name)
    table = finite._Table(source, finite.probabilities(source))
    beta = np.asarray(finite.projection(source, 2)).real[:, 0]
    v = table.values

    def mu_v(l2: float, a1: float, a: float) -> float:
        base = (v["L2"] == l2) & (v["A1"] == a1) & (v["A2"] == a) & (v["C2"] == 1.0)
        total = 0.0
        for l3 in (0.0, 1.0):
            cell = base & (v["L3"] == l3)
            followed = cell & (v["A3"] == 0.0) & (v["C3"] == 1.0)
            share = float(np.real(table.mass(cell) / table.mass(base)))
            total += share * float(np.real(table.mean(v["Y"], followed)))
        return total

    gram = np.zeros((3, 3))
    moment = np.zeros(3)
    for history, mass in finite.history_law(table, 2):
        phi = source.phi(2, history)
        weight = float(np.real(mass)) * source.weight(history)
        gram += weight * np.outer(phi, phi)
        gamma = mu_v(history["L2"], history["A1"], 1.0) - mu_v(history["L2"], history["A1"], 0.0)
        moment += weight * phi * gamma
    return np.linalg.solve(gram, moment) - beta


def complete_case_bias(name: str = "Q") -> np.ndarray:
    """C-pre's limit less the truth at node 2 (mutation M9, the complete-case means)."""
    source = law(name)
    complete = finite.complete_case_projection(source, 2).ravel(order="F")
    return complete - np.asarray(finite.projection(source, 2)).real.ravel(order="F")


__all__ = [
    "FINITE",
    "LAW_N",
    "LawN",
    "complete_case_bias",
    "curve_sd",
    "draw",
    "efficient_sd",
    "estimand",
    "features_only_bias",
    "finite_names",
    "finite_truths",
    "law",
    "node2_curve",
    "structural_truths",
    "truths",
]
