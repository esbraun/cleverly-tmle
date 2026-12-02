r"""The law, the fits and the exact-law constants of ``case-control-known-prevalence`` (X7 S2).

**Population** (plan Section 5, S2):

.. math::

    W_1 \sim N(0, 1),\ W_2 \sim \mathrm{Bern}(0.4),\
    M = \mathbb{1}[W_1 \ge -0.5] + \mathbb{1}[W_1 \ge 0.5],\
    A \mid W \sim \mathrm{Bern}(\operatorname{expit}(-0.3 + 0.5 W_1 + 0.5 W_2)),

    Y \mid A, W \sim \mathrm{Bern}(\operatorname{expit}(\gamma + 1.2 A + 1.2 W_1 + 0.6 W_2)).

:data:`GAMMA` sets the prevalence :math:`q_0` to :data:`PREVALENCE` = 0.10. ``M`` is a
three-level band of ``W_1``, so it adds no confounding, and every arm adjusts for
``(W_1, W_2, M)`` (``M`` as two indicators): the outcome regression is then logistic and correct
under the population and under each sampling law an arm reads, since each of those multiplies
the outcome odds by a function of ``M`` alone, and the treatment regression is correct under the
population.

**Designs.** Design I draws :math:`n_1` cases and :math:`n_0 = J n_1` controls by rejection from
the population, at :math:`J \in \{1, 3\}`. Design II draws, for each of :math:`n_1` cases,
:math:`J = 2` controls with the case's ``M`` (a matched set). :func:`prevalence_given_match`
gives :math:`q_0(1 \mid m) = P(Y = 1 \mid M = m)`.

**Arms.** ``case_control`` is the primary: design I with the known prevalence and the stratified
variance, design II with :math:`q_0(1 \mid m)` and the set variance. ``iid_rows`` (design I) is
the same fit at the same weights held as fixed probability weights, whose i.i.d.-row variance is
too large by :math:`q_0^2 m_1^2 / n_1 + (1 - q_0)^2 m_0^2 / n_0`, :math:`m_y = E[D^F \mid Y = y]`.
``own_weights_iid`` (design II) is the primary's fit at the primary's own weights held as fixed
probability weights, whose i.i.d.-row variance drops the within-set covariances.
``unweighted`` (design I) ignores the design. ``design_i_weights`` (design II) weights the
matched sample as if it were a design-I sample.

Every constant is exact but the ``design_i_weights`` arm's SD, which is approximate
(:func:`design_i_weights_sd`): the integrals over ``W_1`` are Gauss-Legendre quadrature at
:data:`NODES` nodes on each band of ``M`` (the normal tails beyond 12 SDs are dropped, below
1e-30), and the binary coordinates are summed. ``test_case_control_known_prevalence_design``
recomputes each constant and checks it against a Monte Carlo.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy import optimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from cleverly import CaseControl
from cleverly.estimators import TMLE
from cleverly.exceptions import PositivityWarning

#: The population's covariate law and coefficients.
P_W2 = 0.4
CUTS = (-0.5, 0.5)
TREATMENT = (-0.3, 0.5, 0.5)
OUTCOME = (1.2, 1.2, 0.6)
PREVALENCE = 0.10
#: The cases per sample of the gated record, and of the reporting-only one.
N1 = 2_000
N1_SMALL = 500
#: Each design: its kind and its controls per case.
DESIGNS = {"design_i_j1": ("I", 1), "design_i_j3": ("I", 3), "design_ii_j2": ("II", 2)}
TARGETS: tuple[Literal["ey1", "ey0", "ate", "rr"], ...] = ("ey1", "ey0", "ate", "rr")
#: The arms each design fits, primary first.
ARMS = {
    "I": ("case_control", "iid_rows", "unweighted"),
    "II": ("case_control", "own_weights_iid", "design_i_weights"),
}
COVARIATES = ["W1", "W2", "M1", "M2"]
NODES = 200
_X, _XW = leggauss(NODES)
_TAIL = 12.0


def _bands() -> list[tuple[int, np.ndarray, np.ndarray]]:
    """``(m, W_1 nodes, weights)`` per band, the weights carrying the normal density."""
    edges = (-_TAIL, *CUTS, _TAIL)
    out = []
    for m, (low, high) in enumerate(itertools.pairwise(edges)):
        z = 0.5 * (high - low) * _X + 0.5 * (high + low)
        out.append((m, z, 0.5 * (high - low) * _XW * norm.pdf(z)))
    return out


def band(w1: Any) -> Any:
    """``M``: the band of ``W_1``."""
    w1 = np.asarray(w1, dtype=float)
    return (w1 >= CUTS[0]).astype(int) + (w1 >= CUTS[1]).astype(int)


def treatment(w1: Any, w2: Any) -> Any:
    """``P(A = 1 | W)``."""
    a, b1, b2 = TREATMENT
    return expit(a + b1 * np.asarray(w1, dtype=float) + b2 * np.asarray(w2, dtype=float))


def outcome(gamma: float, a: Any, w1: Any, w2: Any) -> Any:
    """``P(Y = 1 | A, W)``."""
    ba, b1, b2 = OUTCOME
    return expit(
        gamma
        + ba * np.asarray(a, dtype=float)
        + b1 * np.asarray(w1, dtype=float)
        + b2 * np.asarray(w2, dtype=float)
    )


def _cells(gamma: float) -> list[dict[str, Any]]:
    """Every ``(m, w2, a)`` cell on its ``W_1`` nodes: the mass of ``(W, A)`` and the curves."""
    out = []
    for m, z, weight in _bands():
        for w2, pw in ((0.0, 1.0 - P_W2), (1.0, P_W2)):
            g = treatment(z, w2)
            q1, q0 = outcome(gamma, 1.0, z, w2), outcome(gamma, 0.0, z, w2)
            for a, share in ((1.0, g), (0.0, 1.0 - g)):
                out.append(
                    {
                        "m": m,
                        "mass": weight * pw * share,
                        "g": g,
                        "a": a,
                        "q1": q1,
                        "q0": q0,
                        "qa": q1 if a else q0,
                    }
                )
    return out


def solve_gamma() -> float:
    """The outcome intercept that sets the prevalence to :data:`PREVALENCE`."""

    def prevalence(gamma: float) -> float:
        return float(sum(np.sum(c["mass"] * c["qa"]) for c in _cells(gamma)))

    return float(optimize.brentq(lambda g: prevalence(g) - PREVALENCE, -12.0, 5.0, xtol=1e-14))


def _arm_means(gamma: float) -> tuple[float, float]:
    cells = _cells(gamma)
    # Each (w, a) cell carries share g or 1 - g; sum the arm curves once per w via a = 1 cells.
    ey1 = float(sum(np.sum(c["mass"] / c["g"] * c["q1"]) for c in cells if c["a"]))
    ey0 = float(sum(np.sum(c["mass"] / c["g"] * c["q0"]) for c in cells if c["a"]))
    return ey1, ey0


def truths(gamma: float) -> dict[str, float]:
    """``ey1``, ``ey0``, ``ate`` and ``rr`` of the population."""
    ey1, ey0 = _arm_means(gamma)
    return {"ey1": ey1, "ey0": ey0, "ate": ey1 - ey0, "rr": ey1 / ey0}


def prevalence_given_match_exact(gamma: float) -> dict[int, float]:
    """``q_0(1 | m) = P(Y = 1 | M = m)``, by quadrature."""
    cases = dict.fromkeys(range(3), 0.0)
    mass = dict.fromkeys(range(3), 0.0)
    for c in _cells(gamma):
        cases[c["m"]] += float(np.sum(c["mass"] * c["qa"]))
        mass[c["m"]] += float(np.sum(c["mass"]))
    return {m: cases[m] / mass[m] for m in range(3)}


#: The constants, fixed here and recomputed by ``test_case_control_known_prevalence_design``.
GAMMA = -3.7774692177
TRUTH = {"ey1": 0.1350138744, "ey0": 0.0518183493, "ate": 0.0831955251, "rr": 2.6055224871}
PREVALENCE_GIVEN_MATCH = {0: 0.0165408964, 1: 0.0629902844, 2: 0.2293917397}


def prevalence_given_match() -> dict[int, float]:
    """The declared :math:`q_0(1 \\mid m)`, keyed by the level of ``M``."""
    return dict(PREVALENCE_GIVEN_MATCH)


# ----------------------------------------------------------------- draws


def _population(rng: np.random.Generator, size: int) -> pd.DataFrame:
    w1 = rng.normal(size=size)
    w2 = rng.binomial(1, P_W2, size).astype(float)
    a = rng.binomial(1, treatment(w1, w2)).astype(float)
    y = rng.binomial(1, outcome(GAMMA, a, w1, w2)).astype(float)
    m = band(w1)
    return pd.DataFrame(
        {
            "W1": w1,
            "W2": w2,
            "M": m,
            "M1": (m == 1).astype(float),
            "M2": (m == 2).astype(float),
            "A": a,
            "Y": y,
        }
    )


def draw(design: str, n1: int, seed: int) -> pd.DataFrame:
    """One case-control sample of ``n1`` cases, drawn by rejection from the population.

    Design I keeps the first ``n1`` cases and the first ``J n1`` controls of a stream of
    population draws. Design II keeps the first ``n1`` cases, and for each case in order the
    next ``J`` controls of the stream with its ``M``, so the sets are independent. The frame
    carries the set id ``set`` and the design-I weights ``w`` (``q0 / n1`` on cases,
    ``(1 - q0) / n0`` on controls).
    """
    kind, j = DESIGNS[design]
    rng = np.random.default_rng(seed)
    batch = int(4 * n1 / PREVALENCE)
    pool = _population(rng, batch)
    while int(pool["Y"].sum()) < n1:
        pool = pd.concat([pool, _population(rng, batch)], ignore_index=True)
    cases = pool[pool["Y"] == 1.0].iloc[:n1].reset_index(drop=True)
    controls: list[pd.DataFrame] = []
    if kind == "I":
        pool_controls = pool[pool["Y"] == 0.0]
        while len(pool_controls) < j * n1:
            more = _population(rng, batch)
            pool_controls = pd.concat([pool_controls, more[more["Y"] == 0.0]], ignore_index=True)
        controls.append(pool_controls.iloc[: j * n1].assign(set=-1))
    else:
        need = cases["M"].value_counts().to_dict()
        by_level = {m: pool[(pool["Y"] == 0.0) & (pool["M"] == m)] for m in range(3)}
        while any(len(by_level[m]) < j * need.get(m, 0) for m in range(3)):
            more = _population(rng, batch)
            for m in range(3):
                extra = more[(more["Y"] == 0.0) & (more["M"] == m)]
                by_level[m] = pd.concat([by_level[m], extra], ignore_index=True)
        taken = dict.fromkeys(range(3), 0)
        for index, level in enumerate(cases["M"].to_numpy()):
            start = taken[int(level)]
            rows = by_level[int(level)].iloc[start : start + j].assign(set=index)
            taken[int(level)] = start + j
            controls.append(rows)
    cases = cases.assign(set=np.arange(n1))
    frame = pd.concat([cases, *controls], ignore_index=True)
    n0 = len(frame) - n1
    frame["w"] = np.where(frame["Y"] == 1.0, PREVALENCE / n1, (1.0 - PREVALENCE) / n0)
    if kind == "II":
        q = frame["M"].map(PREVALENCE_GIVEN_MATCH).to_numpy(dtype=float)
        control = PREVALENCE * (1.0 - q) / (q * j * n1)
        frame["w_own"] = np.where(frame["Y"] == 1.0, PREVALENCE / n1, control)
    return frame


# ----------------------------------------------------------------- fits


def _flat() -> LogisticRegression:
    return LogisticRegression(C=np.inf, max_iter=5000)


def estimator(seed: int) -> TMLE:
    """The TMLE every arm fits: logistic outcome and treatment models on ``(W, M)``."""
    return TMLE(
        outcome_learner=_flat(),
        treatment_learner=_flat(),
        cross_fit=False,
        simultaneous=False,
        random_state=seed,
        estimands=TARGETS,
    )


def arguments(arm: str, design: str) -> dict[str, Any]:
    """The fit arguments of one arm on one design."""
    kind, _ = DESIGNS[design]
    roles: dict[str, Any] = {"outcome": "Y", "treatment": "A", "covariates": list(COVARIATES)}
    if arm == "case_control":
        if kind == "I":
            return {**roles, "case_control": CaseControl(prevalence=PREVALENCE)}
        declaration = CaseControl(
            matched_set="set", matched_on="M", prevalence_given_match=prevalence_given_match()
        )
        return {**roles, "case_control": declaration}
    if arm in ("iid_rows", "design_i_weights"):
        return {**roles, "weights": "w"}
    if arm == "own_weights_iid":
        return {**roles, "weights": "w_own"}
    if arm == "unweighted":
        return roles
    raise KeyError(f"case-control-known-prevalence has no arm {arm!r}")


def fit(arm: str, design: str, frame: pd.DataFrame, seed: int) -> Any:
    """Fit one arm on one sample and return its single result.

    A failure is re-raised unchanged, with a note naming the arm: the replication loop judges it
    by its class and innermost frame (``tests/studies/evidence/replication.py``), so a
    recordable failure costs the sample one replicate of its design under the study's failure
    bound, and the pilot counts it against the arm.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PositivityWarning)
            return estimator(seed).fit(frame, **arguments(arm, design)).single()
    except Exception as error:
        error.add_note(f"case-control-known-prevalence: arm {arm!r} on {design!r}")
        raise


# ----------------------------------------------------------------- exact readings


def _curve(target: str, c: dict[str, Any], y: float, means: tuple[float, float]) -> Any:
    """The full-data EIF of ``target`` (``rr`` on the log scale) in one cell at outcome ``y``."""
    ey1, ey0 = means
    a, g = c["a"], c["g"]
    d1 = a / g * (y - c["q1"]) + c["q1"] - ey1
    d0 = (1.0 - a) / (1.0 - g) * (y - c["q0"]) + c["q0"] - ey0
    return {"ey1": d1, "ey0": d0, "ate": d1 - d0, "rr": d1 / ey1 - d0 / ey0}[target]


def _moments(curve: Any, gamma: float) -> dict[tuple[int, int], tuple[float, float, float]]:
    """``(P(Y = y, M = m), E[D | y, m], E[D^2 | y, m])`` of ``curve(cell, y)`` under the population."""
    sums: dict[tuple[int, int], list[float]] = {
        (y, m): [0.0, 0.0, 0.0] for y in (0, 1) for m in range(3)
    }
    for c in _cells(gamma):
        for y in (0, 1):
            mass = c["mass"] * (c["qa"] if y else 1.0 - c["qa"])
            d = curve(c, float(y))
            total = sums[y, c["m"]]
            total[0] += float(np.sum(mass))
            total[1] += float(np.sum(mass * d))
            total[2] += float(np.sum(mass * d**2))
    return {key: (p, first / p, second / p) for key, (p, first, second) in sums.items()}


def curve_moments(
    target: str, gamma: float = GAMMA
) -> dict[tuple[int, int], tuple[float, float, float]]:
    """``(P(Y = y, M = m), E[D | y, m], E[D^2 | y, m])`` of the full-data EIF, by outcome and band."""
    means = _arm_means(gamma)
    return _moments(lambda c, y: _curve(target, c, y, means), gamma)


def _case_shares(moments: dict[tuple[int, int], tuple[float, float, float]]) -> dict[int, float]:
    """``P(M = m | Y = 1)``."""
    p1 = sum(moments[1, m][0] for m in range(3))
    return {m: moments[1, m][0] / p1 for m in range(3)}


def matched_control_weight(m: int, gamma: float = GAMMA) -> float:
    """:math:`\\bar q(m) = (1 - q_0) P(m \\mid 0) / P(m \\mid 1)`, the control weight of a set at ``m``.

    It equals :math:`q_0 (1 - q_0(1 \\mid m)) / q_0(1 \\mid m)`: the library's design-II weights
    (a case 1, a control :math:`(1 - q(m)) / (q(m) J)`) times the common factor :math:`q_0`.
    """
    moments = curve_moments("ey1", gamma)
    p0 = sum(moments[0, m_][0] for m_ in range(3))
    return (1.0 - PREVALENCE) * (moments[0, m][0] / p0) / _case_shares(moments)[m]


def _set_variance(
    moments: dict[tuple[int, int], tuple[float, float, float]],
    control_weight: dict[int, float],
    j: int,
    *,
    iid_rows: bool = False,
) -> float:
    """``n_1`` times the variance of a design-II estimate whose curve has ``moments``.

    A set holds a case at weight :math:`q_0` and ``J`` controls at ``control_weight[m] / J``
    each. The set is the unit: :math:`E_{m \\mid 1}[q_0^2 E[D^2 \\mid 1, m] + 2 q_0 \\bar q
    m_1(m) m_0(m) + \\bar q^2 (\\operatorname{Var}(D \\mid 0, m) / J + m_0(m)^2)]`. With
    ``iid_rows`` the rows are read as independent, which drops the within-set covariances:
    :math:`E_{m \\mid 1}[q_0^2 E[D^2 \\mid 1, m] + \\bar q^2 E[D^2 \\mid 0, m] / J]`.
    """
    variance = 0.0
    for m, case_share in _case_shares(moments).items():
        q_bar = control_weight[m]
        _, m1, s1 = moments[1, m]
        _, m0, s0 = moments[0, m]
        if iid_rows:
            within = PREVALENCE**2 * s1 + q_bar**2 * s0 / j
        else:
            within = PREVALENCE**2 * s1 + 2.0 * PREVALENCE * q_bar * m1 * m0
            within += q_bar**2 * ((s0 - m0**2) / j + m0**2)
        variance += case_share * within
    return variance


def _by_outcome(
    moments: dict[tuple[int, int], tuple[float, float, float]], y: int
) -> tuple[float, float, float]:
    p = sum(moments[y, m][0] for m in range(3))
    first = sum(moments[y, m][0] * moments[y, m][1] for m in range(3)) / p
    second = sum(moments[y, m][0] * moments[y, m][2] for m in range(3)) / p
    return p, first, second


def set_sd(target: str, design: str, gamma: float = GAMMA) -> float:
    """The SD of the primary's set curve: its estimate's SD times :math:`\\sqrt{n_1}`.

    Design I: :math:`q_0^2 \\operatorname{Var}(D \\mid 1) + (1 - q_0)^2
    \\operatorname{Var}(D \\mid 0) / J`. Design II: with :math:`\\bar q(m) = (1 - q_0) P(m \\mid 0)
    / P(m \\mid 1)` the control weight of a set whose case has ``M = m``,
    :math:`E_{m \\mid 1}[q_0^2 E[D^2 \\mid 1, m] + 2 q_0 \\bar q m_1(m) m_0(m) + \\bar q^2
    (\\operatorname{Var}(D \\mid 0, m) / J + m_0(m)^2)]`.
    """
    kind, j = DESIGNS[design]
    moments = curve_moments(target, gamma)
    if kind == "I":
        _, m1, s1 = _by_outcome(moments, 1)
        _, m0, s0 = _by_outcome(moments, 0)
        variance = PREVALENCE**2 * (s1 - m1**2) + (1.0 - PREVALENCE) ** 2 * (s0 - m0**2) / j
        return float(np.sqrt(variance))
    weights = {m: matched_control_weight(m, gamma) for m in range(3)}
    variance = _set_variance(moments, weights, j)
    return float(np.sqrt(variance))


def iid_row_se_ratio(target: str, design: str, gamma: float = GAMMA) -> float:
    """The i.i.d.-row arm's predicted SE ratio on design I: :math:`\\sqrt{(V + E) / V}`.

    ``V`` is the stratified variance of :func:`set_sd` over :math:`n_1` and ``E`` the excess
    :math:`q_0^2 m_1^2 / n_1 + (1 - q_0)^2 m_0^2 / n_0` at :math:`n_0 = J n_1`; the ratio does
    not depend on :math:`n_1`.
    """
    kind, j = DESIGNS[design]
    if kind != "I":
        raise ValueError("the i.i.d.-row control is declared on design I only")
    moments = curve_moments(target, gamma)
    _, m1, _ = _by_outcome(moments, 1)
    _, m0, _ = _by_outcome(moments, 0)
    excess = PREVALENCE**2 * m1**2 + (1.0 - PREVALENCE) ** 2 * m0**2 / j
    variance = set_sd(target, design, gamma) ** 2
    return float(np.sqrt((variance + excess) / variance))


def own_weights_iid_se_ratio(
    target: str, design: str = "design_ii_j2", gamma: float = GAMMA
) -> float:
    """The design-II i.i.d.-row witness's predicted SE ratio: :math:`\\sqrt{V_{\\mathrm{rows}} / V}`.

    The witness fits design II at its own weights (:math:`q_0` on a case,
    :math:`\\bar q(m) / J` on a control) held as fixed probability weights, so its estimate is
    the primary's and only its variance differs: it reads the rows as independent and drops the
    within-set covariances that :func:`set_sd` keeps. The ratio does not depend on :math:`n_1`.
    """
    kind, j = DESIGNS[design]
    if kind != "II":
        raise ValueError("the own-weights i.i.d.-row witness is declared on design II only")
    moments = curve_moments(target, gamma)
    weights = {m: matched_control_weight(m, gamma) for m in range(3)}
    rows = _set_variance(moments, weights, j, iid_rows=True)
    return float(np.sqrt(rows / _set_variance(moments, weights, j)))


def _reweighted_limit(target: str, factor: Any, gamma: float) -> float:
    """The functional of the law with density :math:`p(x) f(y, m)`, by quadrature.

    With an outcome model correct for that law (its outcome odds are the population's times a
    function of ``M``), the TMLE converges to the law's own functional:
    :math:`E[Q_f(a, W)]` with ``W`` from the law's marginal and :math:`Q_f = Q f(1, m) /
    (Q f(1, m) + (1 - Q) f(0, m))`.
    """
    top1 = top0 = total = 0.0
    for c in _cells(gamma):
        if not c["a"]:
            continue
        mass_w = c["mass"] / c["g"]  # the mass of W, once per w
        f1, f0 = factor(1, c["m"]), factor(0, c["m"])
        qbar = c["g"] * c["q1"] + (1.0 - c["g"]) * c["q0"]
        marginal = mass_w * (qbar * f1 + (1.0 - qbar) * f0)
        q1 = c["q1"] * f1 / (c["q1"] * f1 + (1.0 - c["q1"]) * f0)
        q0 = c["q0"] * f1 / (c["q0"] * f1 + (1.0 - c["q0"]) * f0)
        top1 += float(np.sum(marginal * q1))
        top0 += float(np.sum(marginal * q0))
        total += float(np.sum(marginal))
    ey1, ey0 = top1 / total, top0 / total
    return {"ey1": ey1, "ey0": ey0, "ate": ey1 - ey0, "rr": ey1 / ey0}[target]


def unweighted_limit(target: str, design: str, gamma: float = GAMMA) -> float:
    """The unweighted arm's limit on design I: the functional of the case-control law."""
    _, j = DESIGNS[design]
    case_factor = (1.0 / (1.0 + j)) / PREVALENCE
    control_factor = (j / (1.0 + j)) / (1.0 - PREVALENCE)
    return _reweighted_limit(target, lambda y, m: case_factor if y else control_factor, gamma)


def design_i_weights_limit(target: str, gamma: float = GAMMA) -> float:
    """The limit of design II weighted as design I: controls follow ``P(x | 0) P(m|1)/P(m|0)``."""
    return _reweighted_limit(target, _design_i_weights_factor(gamma), gamma)


def _design_i_weights_factor(gamma: float) -> Any:
    """``f(y, m)``: the density of design II weighted as design I, over the population's."""
    given = prevalence_given_match_exact(gamma)
    moments = curve_moments("ey1", gamma)
    p_m = {m: moments[0, m][0] + moments[1, m][0] for m in range(3)}
    case_share = {m: given[m] * p_m[m] / PREVALENCE for m in range(3)}
    control_share = {m: (1.0 - given[m]) * p_m[m] / (1.0 - PREVALENCE) for m in range(3)}
    return lambda y, m: 1.0 if y else case_share[m] / control_share[m]


def design_i_weights_sd(target: str, design: str = "design_ii_j2", gamma: float = GAMMA) -> float:
    """The approximate SD of the ``design_i_weights`` arm, times :math:`\\sqrt{n_1}`.

    The arm's estimate is a weighted mean of :math:`D_f`, the full-data EIF under the
    misweighted law :math:`p f` of :func:`design_i_weights_limit` (``rr`` on the log scale), at a
    case weight :math:`q_0` and a control weight :math:`(1 - q_0) / J`. The matched set is the
    unit, as in :func:`set_sd`. It is approximate: :math:`D_f` carries the law's own
    :math:`P_f(A \\mid W)`, which the arm's logistic treatment model fits only to
    :math:`O(q_0)`, and the term a misspecified treatment model adds is left out. It feeds only
    the control's power, which the pilot re-reads at its measured SD.
    """
    kind, j = DESIGNS[design]
    if kind != "II":
        raise ValueError("the design_i_weights arm is declared on design II only")
    factor = _design_i_weights_factor(gamma)
    ey1 = design_i_weights_limit("ey1", gamma)
    ey0 = design_i_weights_limit("ey0", gamma)

    def curve(c: dict[str, Any], y: float) -> Any:
        f1, f0 = factor(1, c["m"]), factor(0, c["m"])
        g, q1, q0 = c["g"], c["q1"], c["q0"]
        q1f = q1 * f1 / (q1 * f1 + (1.0 - q1) * f0)
        q0f = q0 * f1 / (q0 * f1 + (1.0 - q0) * f0)
        treated = g * (q1 * f1 + (1.0 - q1) * f0)
        gf = treated / (treated + (1.0 - g) * (q0 * f1 + (1.0 - q0) * f0))
        a = c["a"]
        d1 = a / gf * (y - q1f) + q1f - ey1
        d0 = (1.0 - a) / (1.0 - gf) * (y - q0f) + q0f - ey0
        return {"ey1": d1, "ey0": d0, "ate": d1 - d0, "rr": d1 / ey1 - d0 / ey0}[target]

    moments = _moments(curve, gamma)
    weights = dict.fromkeys(range(3), 1.0 - PREVALENCE)
    return float(np.sqrt(_set_variance(moments, weights, j)))


def log_scale(target: str, value: float) -> float:
    """A target's value on its inference scale: the log for ``rr``."""
    return float(np.log(value)) if target == "rr" else float(value)
