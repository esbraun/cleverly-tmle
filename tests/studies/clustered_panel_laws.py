r"""The clustered panel laws of X54 (l)'s longitudinal studies (S-l2, S-l3; plan 5.2).

One law family covers the 30 panel designs of the ``LTMLE`` floor tables: 1 to 3 treatment
nodes, 2 or 3 treatment levels or a continuous dose, uncensored or censored, and an
end-of-study, survival or competing-risk outcome.

**Rows.** Baseline :math:`W_1, W_2 \sim N(0, 1)`. At node :math:`k = 1, \dots, K`: a binary
covariate :math:`L_k \sim \mathrm{Bern}\{\mathrm{expit}(-0.3 + 0.5 W_1 + 0.6 s_{k-1})\}` for
:math:`k \ge 2` and :math:`L_1 \equiv 0` (no column); the treatment :math:`A_k`; under
censoring, :math:`C_k = 0` (censored) with probability
:math:`\mathrm{expit}(-2.5 + 0.3 W_1 + 0.3 L_k)` after :math:`A_k`, monotone. Here
:math:`s_k = a_k / (\ell - 1)` on a categorical design with :math:`\ell` levels and
:math:`s_k = a_k` on a continuous one. A categorical treatment takes level :math:`j` with
probability proportional to :math:`\exp\{(j - (\ell - 1)/2)(0.4 W_2 + 0.5 L_k)\}`; a continuous
one is :math:`N(0.4 W_2 + 0.5 L_k, 1)`.

**Outcomes.** End of study: :math:`p = \mathrm{expit}(-0.4 + 0.4 W_1 + 0.3 W_2 + \sum_k 0.5 s_k
+ 0.4 L_K)`, drawn from :math:`p + \delta u \min(p, 1 - p)`, :math:`\delta = 0.95`, with
:math:`u` the cluster's latent for the row's :math:`A_1` level (per sign of :math:`A_1` on a
continuous design). Survival: the hazard :math:`h_k = \mathrm{expit}(b_k + 0.4 W_1 + 0.3 W_2 -
0.4 s_k + 0.3 L_k)`, :math:`b_1 = 0.2`, :math:`b_k = -1.5` for :math:`k \ge 2`, perturbed by an
independent latent per node and :math:`A_1` level. Competing: the same all-cause hazard, and
cause 1 (``R``) with share :math:`\pi_k = \mathrm{expit}(0.15 + 0.3 W_1 - 0.3 s_k)` perturbed by
a further independent latent; cause 2 is ``D``. After an event the row's later covariate,
treatment and censoring columns are missing and its event column carries forward.

**Latents.** :math:`u = s v`, :math:`s` Rademacher, :math:`v \sim U[0.5, 1]` (``"scaled"``, the
declared latent); ``"step"`` is the clause-1 latent step of plan 5.2, :math:`v \sim U[0.75, 1]`.
Every latent has :math:`E[u] = 0` and is independent of every other latent and of every
variable drawn before the node it perturbs, and no later variable reads it.

**Truths.** Each regimen's mean, risk or cause incidence is a sum of products of one perturbed
factor per node, so its expectation over the latents equals the unperturbed value (plan 5.2,
the argument of :mod:`tests.studies.clustered_longitudinal_laws` extended to one latent per
node). :func:`truths` computes the unperturbed values exactly up to quadrature: an enumeration
over :math:`(L_2, \dots, L_K)`, Gauss-Legendre in :math:`(W_1, W_2)` on each half-line (so the
sign rules integrate without a kink inside a cell), and Gauss-Hermite in each continuous dose.

**Sizes.** ``"equal40"`` gives every cluster 40 rows; ``"unequal40"`` draws each size uniformly
from 10 to 70, independently of every row variable.

**Streams.** Sizes, latents and the rows come from the child streams ``[seed, 11, 0]``,
``[seed, 11, 1]`` and ``[seed, 11, 2]`` of the replication seed, so an ``equal40`` and an
``unequal40`` draw at one seed share their latents.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from scipy.special import expit

from cleverly import _inference_status

DELTA: Final[float] = 0.95
LATENT_LOWER: Final[Mapping[str, float]] = {"scaled": 0.5, "step": 0.75}
SIZE_LAWS: Final[tuple[str, ...]] = ("equal40", "unequal40")
CLUSTER_SIZE: Final[int] = 40
UNEQUAL_RANGE: Final[tuple[int, int]] = (10, 70)
ID: Final[str] = "id"
#: The continuous designs' shifts (plan 5.2): the natural course and +-0.5 at every node.
SHIFTS: Final[tuple[float, ...]] = (0.0, 0.5, -0.5)
#: The stochastic regimen's probability of the top level, by ``L_k``.
STOCHASTIC_INTERCEPT: Final[float] = 0.4
STOCHASTIC_SLOPE: Final[float] = 0.8

#: The causes of a competing design, in report order.
CAUSES: Final[tuple[str, ...]] = ("relapse", "death")

Levels = int | Literal["continuous"]


@dataclasses.dataclass(frozen=True)
class PanelDesign:
    """One panel design: treatment nodes, levels, censoring and outcome (plan 1.2 item 3)."""

    nodes: int
    levels: Levels
    censoring: Literal["none", "censored"]
    outcome: Literal["end", "survival", "competing"]

    @property
    def name(self) -> str:
        """``k<nodes>_l<levels>_<censoring>_<outcome>``, the design's key in cells and tables."""
        levels = "c" if self.levels == "continuous" else str(self.levels)
        return f"k{self.nodes}_l{levels}_{self.censoring}_{self.outcome}"

    @property
    def package(self) -> _inference_status.PanelDesign:
        """The package's key of the same design."""
        return _inference_status.PanelDesign(self.nodes, self.levels, self.censoring, self.outcome)

    @property
    def continuous(self) -> bool:
        """Whether the dose is continuous."""
        return self.levels == "continuous"

    @property
    def top(self) -> int:
        """The top level of a categorical design."""
        if self.continuous:
            raise ValueError("a continuous design has no top level")
        return int(self.levels) - 1

    def horizons(self) -> tuple[int, ...]:
        """The nodes at which the design's curves are read (the end only for ``"end"``)."""
        return (self.nodes,) if self.outcome == "end" else tuple(range(1, self.nodes + 1))


_CENSORING: Final[tuple[Literal["none", "censored"], ...]] = ("none", "censored")
_CURVES: Final[tuple[Literal["survival", "competing"], ...]] = ("survival", "competing")


def _designs() -> tuple[PanelDesign, ...]:
    end = [
        PanelDesign(k, levels, cens, "end")
        for k in (1, 2, 3)
        for levels in (2, 3)
        for cens in _CENSORING
    ]
    curves = [
        PanelDesign(k, levels, cens, outcome)
        for outcome in _CURVES
        for k in (2, 3)
        for levels in (2, 3)
        for cens in _CENSORING
    ]
    continuous = [
        PanelDesign(1, "continuous", "none", "end"),
        PanelDesign(2, "continuous", "censored", "end"),
    ]
    return (*end, *curves, *continuous)


#: The 30 designs: 12 categorical end-of-study, 16 categorical curves, 2 continuous.
DESIGNS: Final[tuple[PanelDesign, ...]] = _designs()
DESIGNS_BY_NAME: Final[Mapping[str, PanelDesign]] = {design.name: design for design in DESIGNS}


# ------------------------------------------------------------------------------ regimens


@dataclasses.dataclass(frozen=True)
class Regimen:
    """A declared regimen of plan 5.2, as the level each node assigns (or its probabilities).

    ``kind`` is ``"static"``, ``"rule"``, ``"adverse"``, ``"stochastic"`` or ``"shift"``.
    ``level`` is a static plan's level by node; ``shift`` a continuous design's shift.
    """

    name: str
    kind: str
    level: tuple[int, ...] = ()
    shift: float = 0.0


def regimens(design: PanelDesign) -> tuple[Regimen, ...]:
    """The design's declared regimens, in fit order (plan 5.2)."""
    k = design.nodes
    if design.continuous:
        names = {0.0: "natural", 0.5: "shift_up", -0.5: "shift_down"}
        return tuple(Regimen(names[delta], "shift", shift=delta) for delta in SHIFTS)
    top = design.top
    out = [Regimen("never", "static", (0,) * k), Regimen("always", "static", (top,) * k)]
    if design.levels == 2 and k >= 2:
        out.append(Regimen("first", "static", (top,) + (0,) * (k - 1)))
    if design.levels == 3:
        out.append(Regimen("middle", "static", (1,) * k))
    out += [
        Regimen("rule", "rule"),
        Regimen("adverse", "adverse"),
        Regimen("stochastic", "stochastic"),
    ]
    return tuple(out)


def rule_level(
    regimen: Regimen, design: PanelDesign, node: int, w1: Any, w2: Any, l_k: Any
) -> np.ndarray:
    """The level a deterministic regimen assigns at ``node`` (1-based), elementwise."""
    shape = np.broadcast(np.asarray(w1), np.asarray(w2), np.asarray(l_k)).shape
    if regimen.kind == "static":
        return np.full(shape, regimen.level[node - 1], dtype=float)
    top = design.top
    one = design.nodes == 1
    if regimen.kind == "rule":
        if one:
            follow = np.asarray(w1) > 0
        elif node == 1:
            follow = np.ones(shape, dtype=bool)
        else:
            follow = np.asarray(l_k) == 1
    elif regimen.kind == "adverse":
        follow = np.asarray(w2) < 0 if one or node == 1 else np.asarray(l_k) == 0
    else:
        raise ValueError(f"{regimen.kind} is not deterministic")
    return np.broadcast_to(np.where(follow, top, 0), shape).astype(float)


def stochastic_top(l_k: Any) -> np.ndarray:
    """The stochastic regimen's probability of the top level (level 0 otherwise)."""
    return expit(STOCHASTIC_INTERCEPT + STOCHASTIC_SLOPE * np.asarray(l_k, dtype=float))


# ------------------------------------------------------------------------- the generating law


def _scale(design: PanelDesign, a: Any) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a if design.continuous else a / (int(design.levels) - 1)


def covariate_probability(w1: Any, s_previous: Any) -> np.ndarray:
    """:math:`P(L_k = 1)` for :math:`k \\ge 2`."""
    return expit(-0.3 + 0.5 * np.asarray(w1) + 0.6 * np.asarray(s_previous))


def treatment_probabilities(design: PanelDesign, w2: Any, l_k: Any) -> np.ndarray:
    """A categorical design's level probabilities, last axis by level."""
    levels = int(design.levels)
    index = 0.4 * np.asarray(w2, dtype=float) + 0.5 * np.asarray(l_k, dtype=float)
    centred = np.arange(levels) - (levels - 1) / 2.0
    logits = index[..., None] * centred
    logits -= logits.max(axis=-1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=-1, keepdims=True)


def treatment_mean(w2: Any, l_k: Any) -> np.ndarray:
    """A continuous design's dose mean (unit variance)."""
    return 0.4 * np.asarray(w2, dtype=float) + 0.5 * np.asarray(l_k, dtype=float)


def censoring_probability(w1: Any, l_k: Any) -> np.ndarray:
    """:math:`P(C_k = 0)`, the probability of being censored after :math:`A_k`."""
    return expit(-2.5 + 0.3 * np.asarray(w1) + 0.3 * np.asarray(l_k))


def end_probability(w1: Any, w2: Any, s_sum: Any, l_last: Any) -> np.ndarray:
    """The end-of-study outcome probability."""
    return expit(
        -0.4
        + 0.4 * np.asarray(w1)
        + 0.3 * np.asarray(w2)
        + 0.5 * np.asarray(s_sum)
        + 0.4 * np.asarray(l_last)
    )


def hazard(node: int, w1: Any, w2: Any, s_k: Any, l_k: Any) -> np.ndarray:
    """The all-cause hazard at ``node`` (1-based)."""
    base = 0.2 if node == 1 else -1.5
    return expit(
        base
        + 0.4 * np.asarray(w1)
        + 0.3 * np.asarray(w2)
        - 0.4 * np.asarray(s_k)
        + 0.3 * np.asarray(l_k)
    )


def cause_share(w1: Any, s_k: Any) -> np.ndarray:
    """The share of an event at a node that is cause 1 (``R``)."""
    return expit(0.15 + 0.3 * np.asarray(w1) - 0.3 * np.asarray(s_k))


def _perturb(p: np.ndarray, u: np.ndarray) -> np.ndarray:
    return p + DELTA * u * np.minimum(p, 1.0 - p)


def columns(design: PanelDesign) -> dict[str, Any]:
    """The ``LTMLE.fit`` node keywords of a design's frame, outcome included."""
    k = design.nodes
    nodes: dict[str, Any] = {
        "baseline": ["W1", "W2"],
        "treatment": [f"A{j}" for j in range(1, k + 1)],
        "time_varying": [[]] + [[f"L{j}"] for j in range(2, k + 1)],
    }
    if design.censoring == "censored":
        nodes["censoring"] = [f"C{j}" for j in range(1, k + 1)]
    if design.outcome == "end":
        nodes["outcome"] = "Y"
    elif design.outcome == "survival":
        nodes["outcome"] = [f"Y{j}" for j in range(1, k + 1)]
    else:
        nodes["outcome"] = {
            "relapse": tuple(f"R{j}" for j in range(1, k + 1)),
            "death": tuple(f"D{j}" for j in range(1, k + 1)),
        }
    return nodes


def cluster_sizes(sizes: str, clusters: int, rng: np.random.Generator) -> np.ndarray:
    """One draw of the cluster sizes."""
    if sizes == "equal40":
        return np.full(clusters, CLUSTER_SIZE)
    if sizes == "unequal40":
        low, high = UNEQUAL_RANGE
        return rng.integers(low, high + 1, size=clusters)
    raise KeyError(sizes)


def _latents(rng: np.random.Generator, shape: tuple[int, ...], latent: str) -> np.ndarray:
    sign = rng.choice((-1.0, 1.0), size=shape)
    return sign * rng.uniform(LATENT_LOWER[latent], 1.0, size=shape)


def draw(
    design: PanelDesign,
    clusters: int,
    sizes: str,
    seed: int,
    *,
    latent: str = "scaled",
    regimen: Regimen | None = None,
    shared_latent: bool = False,
) -> pd.DataFrame:
    """One clustered draw of ``design`` at ``clusters`` clusters of ``sizes``.

    With ``regimen``, the draw is the regimen's counterfactual: every treatment is set by the
    regimen (a stochastic one drawn, a shift added to the natural dose) and nobody is censored,
    so the outcome columns' means are the regimen's truths (test 10's Monte Carlo).
    ``shared_latent`` is test 10's mutation control: one latent per cluster and arm for every
    perturbed factor, which breaks the independence the truths rest on.
    """
    size_rng, latent_rng, rng = (np.random.default_rng([seed, 11, j]) for j in range(3))
    size = cluster_sizes(sizes, clusters, size_rng)
    n = int(size.sum())
    cluster = np.repeat(np.arange(clusters), size)
    arms = 2 if design.continuous else int(design.levels)
    k = design.nodes
    # One latent per (cluster, A1 arm) for each perturbed factor: the end outcome or, on a curve
    # design, each node's hazard and (competing) each node's cause share.
    factors = 1 if design.outcome == "end" else (k if design.outcome == "survival" else 2 * k)
    u = _latents(latent_rng, (factors, clusters, arms), latent)
    if shared_latent:
        u = np.broadcast_to(u[:1], u.shape)

    w1 = rng.standard_normal(n)
    w2 = rng.standard_normal(n)
    frame: dict[str, np.ndarray] = {ID: cluster.astype(float), "W1": w1, "W2": w2}
    alive = np.ones(n, dtype=bool)  # observed and event-free entering the node
    s_previous = np.zeros(n)
    s_sum = np.zeros(n)
    l_k = np.zeros(n)
    arm = np.zeros(n, dtype=int)
    survival_so_far = np.zeros(n, dtype=bool)  # event happened (curve designs)
    cause_so_far = np.zeros(n)  # 1 relapse, 2 death
    for node in range(1, k + 1):
        if node >= 2:
            l_draw = (rng.uniform(size=n) < covariate_probability(w1, s_previous)).astype(float)
            l_k = l_draw
            frame[f"L{node}"] = np.where(alive, l_draw, np.nan)
        if design.continuous:
            a = treatment_mean(w2, l_k) + rng.standard_normal(n)
            if regimen is not None:
                a = a + regimen.shift
        else:
            cumulative = np.cumsum(treatment_probabilities(design, w2, l_k), axis=1)
            a = (rng.uniform(size=n)[:, None] > cumulative).sum(axis=1).astype(float)
            if regimen is not None and regimen.kind == "stochastic":
                a = np.where(rng.uniform(size=n) < stochastic_top(l_k), float(design.top), 0.0)
            elif regimen is not None:
                a = rule_level(regimen, design, node, w1, w2, l_k)
        if node == 1:
            arm = (a > 0).astype(int) if design.continuous else a.astype(int)
        frame[f"A{node}"] = np.where(alive, a, np.nan)
        s_k = _scale(design, a)
        if design.censoring == "censored" and regimen is None:
            censored = rng.uniform(size=n) < censoring_probability(w1, l_k)
            frame[f"C{node}"] = np.where(alive, np.where(censored, 0.0, 1.0), np.nan)
            alive_after = alive & ~censored
        else:
            alive_after = alive
        if design.outcome != "end":
            h = _perturb(hazard(node, w1, w2, s_k, l_k), u[node - 1, cluster, arm])
            event = alive_after & (rng.uniform(size=n) < h)
            if design.outcome == "competing":
                share = _perturb(cause_share(w1, s_k), u[k + node - 1, cluster, arm])
                relapse = rng.uniform(size=n) < share
                cause_now = np.where(event, np.where(relapse, 1.0, 2.0), 0.0)
                cause_so_far = np.where(survival_so_far, cause_so_far, cause_now)
                observed = alive_after | survival_so_far
                frame[f"R{node}"] = np.where(observed, (cause_so_far == 1).astype(float), np.nan)
                frame[f"D{node}"] = np.where(observed, (cause_so_far == 2).astype(float), np.nan)
            else:
                observed = alive_after | survival_so_far
                frame[f"Y{node}"] = np.where(
                    observed, (survival_so_far | event).astype(float), np.nan
                )
            survival_so_far = survival_so_far | event
            alive = alive_after & ~event
        else:
            alive = alive_after
        s_previous = s_k
        s_sum = s_sum + s_k
    if design.outcome == "end":
        p = _perturb(end_probability(w1, w2, s_sum, l_k), u[0, cluster, arm])
        frame["Y"] = np.where(alive, (rng.uniform(size=n) < p).astype(float), np.nan)
    order = [ID, "W1", "W2"]
    for node in range(1, k + 1):
        order += [c for c in (f"L{node}", f"A{node}", f"C{node}") if c in frame]
        order += [c for c in (f"Y{node}", f"R{node}", f"D{node}") if c in frame]
    order += [c for c in ("Y",) if c in frame]
    return pd.DataFrame({name: frame[name] for name in order})


# ------------------------------------------------------------------------------------ truths

_LEGENDRE_POINTS: Final[int] = 48
_HERMITE_POINTS: Final[int] = 40
_W_LIMIT: Final[float] = 9.0


@functools.cache
def _w_rule() -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and normal-density weights on each half-line of [-9, 9]."""
    x, w = np.polynomial.legendre.leggauss(_LEGENDRE_POINTS)
    half = _W_LIMIT / 2.0
    nodes = np.concatenate([half * x - half, half * x + half])
    weights = np.concatenate([half * w, half * w]) * np.exp(-0.5 * nodes**2) / np.sqrt(2 * np.pi)
    return nodes, weights


@functools.cache
def _dose_rule() -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes and weights for a standard normal dose residual."""
    x, w = np.polynomial.hermite_e.hermegauss(_HERMITE_POINTS)
    return x, w / np.sqrt(2 * np.pi)


def _assign(
    regimen: Regimen,
    design: PanelDesign,
    node: int,
    w1: np.ndarray,
    w2: np.ndarray,
    l_k: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(level, probability) pairs a categorical regimen assigns at a node."""
    if regimen.kind == "stochastic":
        q = stochastic_top(l_k) * np.ones_like(w1)
        return [(np.full_like(w1, design.top), q), (np.zeros_like(w1), 1.0 - q)]
    return [(rule_level(regimen, design, node, w1, w2, l_k) * np.ones_like(w1), np.ones_like(w1))]


def truths(design: PanelDesign, regimen: Regimen) -> dict[str, float]:
    """The regimen's exact truths: ``"mean"`` (end of study), ``"risk_t"`` (survival) or
    ``"relapse_t"`` and ``"death_t"`` (competing) at each horizon ``t``."""
    if design.continuous:
        nodes, weights = _w_rule()
        w1, w2 = np.meshgrid(nodes, nodes, indexing="ij")
        return _continuous_truths(design, regimen, w1, w2, np.outer(weights, weights))
    _, _, _, values = grid_values(design, regimen)
    return {key: float(value.sum()) for key, value in values.items()}


def grid_values(
    design: PanelDesign, regimen: Regimen
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """A categorical regimen's truths before the sum over the baseline grid.

    Returns ``(w1, w2, mass, values)``: the ``(W1, W2)`` quadrature grid, its mass, and for each
    key of :func:`truths` the mass-weighted conditional truth at each grid point, so
    ``values[key] / mass`` is :math:`E[Y^d | W_1, W_2]` and ``values[key].sum()`` the truth.
    S-l3 projects the working model on them (``few_cluster_longitudinal_msm``)."""
    nodes, weights = _w_rule()
    w1, w2 = np.meshgrid(nodes, nodes, indexing="ij")
    mass = np.outer(weights, weights)
    if design.continuous:
        return w1, w2, mass, {"mean": _continuous_grid(design, regimen, w1, w2, mass)}
    k = design.nodes
    # States: (probability mass, s_previous, s_sum, l_k, survival, relapse, death so far),
    # carried as lists of arrays over the (W1, W2) grid, branching on L and the regimen.
    states = [
        (
            mass,
            np.zeros_like(w1),
            np.zeros_like(w1),
            np.zeros_like(w1),
            np.ones_like(w1),
            np.zeros_like(w1),
            np.zeros_like(w1),
        )
    ]
    out: dict[str, np.ndarray] = {}
    for node in range(1, k + 1):
        branched = []
        for prob, s_prev, s_sum, _, surv, rel, dea in states:
            if node >= 2:
                p1 = covariate_probability(w1, s_prev)
                l_options = [(np.ones_like(w1), p1), (np.zeros_like(w1), 1.0 - p1)]
            else:
                l_options = [(np.zeros_like(w1), np.ones_like(w1))]
            for l_val, l_prob in l_options:
                for a_val, a_prob in _assign(regimen, design, node, w1, w2, l_val):
                    s_k = _scale(design, a_val)
                    q = prob * l_prob * a_prob
                    new_surv, new_rel, new_dea = surv, rel, dea
                    if design.outcome != "end":
                        h = hazard(node, w1, w2, s_k, l_val)
                        if design.outcome == "competing":
                            pi = cause_share(w1, s_k)
                            new_rel = rel + surv * h * pi
                            new_dea = dea + surv * h * (1.0 - pi)
                        new_surv = surv * (1.0 - h)
                    branched.append((q, s_k, s_sum + s_k, l_val, new_surv, new_rel, new_dea))
        states = branched
        if design.outcome == "survival":
            out[f"risk_{node}"] = sum(st[0] * (1.0 - st[4]) for st in states)
        elif design.outcome == "competing":
            out[f"relapse_{node}"] = sum(st[0] * st[5] for st in states)
            out[f"death_{node}"] = sum(st[0] * st[6] for st in states)
    if design.outcome == "end":
        out["mean"] = sum(st[0] * end_probability(w1, w2, st[2], st[3]) for st in states)
    return w1, w2, mass, out


def _continuous_truths(
    design: PanelDesign, regimen: Regimen, w1: np.ndarray, w2: np.ndarray, mass: np.ndarray
) -> dict[str, float]:
    """End-of-study mean under a shift of the natural dose at every node."""
    return {"mean": float(_continuous_grid(design, regimen, w1, w2, mass).sum())}


def _continuous_grid(
    design: PanelDesign, regimen: Regimen, w1: np.ndarray, w2: np.ndarray, mass: np.ndarray
) -> np.ndarray:
    """The mass-weighted conditional mean under a shift at each ``(W1, W2)`` grid point."""
    x, xw = _dose_rule()
    total = np.zeros_like(w1)
    k = design.nodes
    if k == 1:
        for e, ew in zip(x, xw, strict=True):
            a = treatment_mean(w2, 0.0) + e + regimen.shift
            total += mass * ew * end_probability(w1, w2, a, 0.0)
        return total
    if k > 2:  # pragma: no cover - no declared continuous design has three nodes
        raise ValueError("continuous designs have at most two nodes")
    for e1, ew1 in zip(x, xw, strict=True):
        a1 = treatment_mean(w2, 0.0) + e1 + regimen.shift
        p1 = covariate_probability(w1, a1)
        for l_val, l_prob in ((1.0, p1), (0.0, 1.0 - p1)):
            inner = np.zeros_like(w1)
            for e2, ew2 in zip(x, xw, strict=True):
                a2 = treatment_mean(w2, l_val) + e2 + regimen.shift
                inner += ew2 * end_probability(w1, w2, a1 + a2, l_val)
            total += mass * ew1 * l_prob * inner
    return total


#: Every regimen's truths by design name and regimen name, computed on first use.
@functools.cache
def design_truths(name: str) -> Mapping[str, Mapping[str, float]]:
    """The truths of every declared regimen of design ``name``."""
    design = DESIGNS_BY_NAME[name]
    return {regimen.name: truths(design, regimen) for regimen in regimens(design)}


__all__ = [
    "DESIGNS",
    "DESIGNS_BY_NAME",
    "PanelDesign",
    "Regimen",
    "columns",
    "design_truths",
    "draw",
    "regimens",
    "truths",
]


# ----------------------------------------------------------------------- the known mechanism


class PanelKnownMechanism:
    """The panel law's generating treatment or censoring probabilities (plan 5.2, test 11).

    A categorical design's mechanism conditioning set is ``[W1, W2, L_2, ..., L_t]`` followed
    by one block of ``levels - 1`` drop-first indicators per earlier treatment, plus the
    current one for the censoring model
    (:meth:`~cleverly.longitudinal.LongitudinalData.history_design`). Its width fixes the node,
    and ``L_t`` sits at column ``t`` for ``t >= 2``. The treatment probabilities read
    ``(W2, L_t)``, the censoring ones ``(W1, L_t)``; class 1 of censoring is "uncensored".
    It fits nothing and is declared parametric, as S-b's known mechanism is.

    It reports the design's declared classes, so the package lines its probability columns up
    by class and they stay the law's. A fold whose node holds one class never reaches it: the
    package refuses a three-level node there and takes the empirical constant at a binary one,
    which is then the fit's probability rather than the law's (re-review n-a).
    """

    cleverly_learner_family = "parametric"

    def __init__(self, kind: str = "treatment", design: str = "k2_l2_censored_end") -> None:
        self.kind = kind
        self.design = design

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """The constructor arguments (scikit-learn protocol)."""
        del deep
        return {"kind": self.kind, "design": self.design}

    def set_params(self, **params: Any) -> PanelKnownMechanism:
        """Set constructor arguments (scikit-learn protocol)."""
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> PanelKnownMechanism:
        """Record the declared classes (every treatment level; censored and uncensored), not
        those the fold happens to see, so the probabilities stay the law's (design review m5).
        """
        del X, y, sample_weight
        design = DESIGNS_BY_NAME[self.design]
        count = int(design.levels) if self.kind == "treatment" else 2
        self.classes_ = np.arange(count, dtype=float)
        return self

    def _node(self, width: int) -> int:
        design = DESIGNS_BY_NAME[self.design]
        block = int(design.levels) - 1
        extra = block if self.kind == "censoring" else 0
        for node in range(1, design.nodes + 1):
            if 2 + (node - 1) + (node - 1) * block + extra == width:
                return node
        raise ValueError(f"unexpected {self.kind} design width {width} for {self.design}")

    def predict_proba(self, X: Any) -> np.ndarray:
        """The generating probabilities, one column per class."""
        matrix = np.asarray(X, dtype=float)
        design = DESIGNS_BY_NAME[self.design]
        node = self._node(matrix.shape[1])
        l_t = matrix[:, node] if node >= 2 else np.zeros(len(matrix))
        if self.kind == "treatment":
            probabilities = treatment_probabilities(design, matrix[:, 1], l_t)
            return probabilities[:, self.classes_.astype(int)]
        censored = censoring_probability(matrix[:, 0], l_t)
        return np.column_stack([censored, 1.0 - censored])
