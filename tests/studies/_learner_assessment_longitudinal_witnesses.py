"""The unit witnesses of the X130 Part C plan at their declared seed counts.

Plan-C section 4 declares some witnesses at seed counts the fast suite cannot take: T4(c),
T5(a), T5(c), T5(e), T5(g) and T5(i). Each function here is one seed of one witness and
returns plain numbers. T6(c) reads true ratios, so the unit test runs it at its declared 200
seeds and the study does not. The unit tests in ``tests/unit/test_learner_assessment_longitudinal.py``
run the same functions on fewer seeds, against bounds at their own count. The study
(``tests/studies/learner_assessment_longitudinal.py``) runs every witness at its declared count
as the ``witness`` kind, and :func:`witness_verdicts` reads the plan's criterion at that count
into the properties columns, so no witness loses its declared power silently.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from cleverly.validation import _density_checks as dc
from tests.studies import _learner_assessment_longitudinal_laws as laws
from tests.studies.fold_floor import few_folds_allowed

#: The unadjusted level of every witness that counts rejections.
LEVEL = 0.05


def _quiet(call: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def _assessment(result: Any, checks: tuple[str, ...], **options: Any) -> Any:
    from cleverly.validation._learner_assessment import learner_assessment

    return _quiet(lambda: learner_assessment(result, checks, **options))


def _check(assessment: Any, name: str) -> Any:
    return next(check for check in assessment.checks if check.name == name)


# ---- T4(c): the cross-fitted slope SE against its spread ----------------------------------------

#: The LC columns with no censoring node.
LC_COLUMNS: Mapping[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2", "A3"],
    "baseline": ["W1", "W2"],
    "time_varying": [["L1"], ["L2"], ["L3"]],
}
#: T4(c)'s slope: node 1's regression step under ``always``.
T4C_KEY = "regression step[regimen=always, t=1]_slope"


def uncensored_lc(n: int, seed: int) -> pd.DataFrame:
    """LC's trajectories with no censoring node."""
    paths = laws._lc_paths(n, np.random.default_rng(seed))
    return pd.DataFrame({k: v for k, v in paths.items() if not k.startswith("pi")})


def linear_lc_fit(n: int, seed: int) -> Any:
    """A cross-fitted correct GLM fit on uncensored LC, whose recursion is exactly linear."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean

    frame = uncensored_lc(n, seed)

    def build() -> Any:
        study = CausalStudy(frame, design=LongitudinalTreatment(**LC_COLUMNS))
        return study.identify(RegimeMean({"always": 1})).estimate(
            outcome_learner=LinearRegression(),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            simultaneous=False,
            n_folds=5,
            q_bounds=laws.LC_Q_BOUNDS,
            random_state=seed,
        )

    return _quiet(build)


def t4c_sample(seed: int, n: int = 1_000) -> dict[str, float]:
    """One seed of T4(c): node 1's slope and its SE on a cross-fitted correct GLM."""
    found = _check(_assessment(linear_lc_fit(n, seed), ("calibration",)), "calibration")
    return {"slope": float(found.values[T4C_KEY]), "se": float(found.values[T4C_KEY + "_se"])}


def t4c_met(rows: Sequence[Mapping[str, Any]]) -> bool:
    """T4(c): the mean SE is at least twice the slopes' empirical SD (a direction witness)."""
    slopes = np.asarray([row["slope"] for row in rows], dtype=float)
    ses = np.asarray([row["se"] for row in rows], dtype=float)
    return bool(slopes.size > 1 and np.mean(ses) >= 2.0 * np.std(slopes))


# ---- T5(a): the level with a fixed known mechanism ------------------------------------------------

#: T5(a)'s cases.
T5A_CASES = ("bernoulli", "three levels", "indicator only")


def fixed_law(n: int, seed: int, levels: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Labels drawn from a fixed known mechanism on one continuous and one binary column."""
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.normal(size=n), rng.integers(0, 2, n)])
    eta = 0.6 * x[:, 0] - 0.4 * x[:, 1]
    if levels == 2:
        p = np.column_stack([1 - expit(eta), expit(eta)])
    else:
        logits = np.column_stack([np.zeros(n), eta, -eta / 2])
        p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    return labels, p, x


def t5a_sample(case: str, seed: int) -> dict[str, bool]:
    """One seed of T5(a): whether the history test rejects at 5% on the known mechanism."""
    labels, p, x = fixed_law(200, seed, 3 if case == "three levels" else 2)
    flags = [False, True]
    if case == "indicator only":
        x, flags = x[:, 1:], [True]
    found = dc.history_test(labels, p, x, flags, np.random.default_rng(seed ^ 0x5A5A), draws=199)
    return {"rejected": bool(found.pvalue <= LEVEL)}


def binomial_range(count: int, level: float = LEVEL, mass: float = 0.99) -> tuple[int, int]:
    """The two-sided ``mass`` range of ``Bin(count, level)``; ``[76, 126]`` at 2,000."""
    tail = (1.0 - mass) / 2.0
    return int(stats.binom.ppf(tail, count, level)), int(stats.binom.ppf(1.0 - tail, count, level))


def t5a_met(rows: Sequence[Mapping[str, Any]]) -> bool:
    """T5(a): the 5% count lies in the 99% binomial range at the run's count."""
    low, high = binomial_range(len(rows))
    return bool(low <= sum(bool(row["rejected"]) for row in rows) <= high)


# ---- T5(c): the reduction blind spot through learners() -------------------------------------------

#: T5(c)'s bases: the default and the two mutations.
T5C_BASES = ("default", "own input", "intercept")


def _t5c_basis(name: str) -> Any:
    if name == "default":
        return None
    if name == "own input":
        return laws.own_input_basis(laws.dropped_index)
    return laws.intercept_basis


def t5c_sample(basis: str, seed: int, n: int = 1_000) -> dict[str, bool]:
    """One seed of T5(c): whether the history test flags P-gdrop on LC with ``basis``."""
    fit = _quiet(lambda: laws.fit("P-gdrop", laws.draw("LC", n, seed), seed))
    check = _check(_assessment(fit, ("history",), history_basis=_t5c_basis(basis)), "history")
    return {"flagged": bool(check.flagged)}


def upper_99(count: int, level: float = LEVEL) -> int:
    """The 99% upper bound of ``Bin(count, level)``."""
    return int(stats.binom.ppf(0.99, count, level))


def t5c_met(basis: str, rows: Sequence[Mapping[str, Any]]) -> bool:
    """T5(c): the default basis flags at least 0.9 of the seeds; each mutation at most the 99%
    upper bound for 5%."""
    flagged = sum(bool(row["flagged"]) for row in rows)
    if basis == "default":
        return bool(flagged >= 0.9 * len(rows))
    return bool(flagged <= upper_99(len(rows)))


# ---- T5(e): cross-fitting conservativeness ---------------------------------------------------------


def t5e_sample(seed: int, n: int = 1_000) -> dict[str, float]:
    """One seed of T5(e): node 2's ``S / mean S*`` for a cross-fitted correct logistic, and the
    oracle's on the same data."""
    frame = laws.draw("LC", n, seed)
    fit = _quiet(lambda: laws.fit("P-ok", frame, seed))
    check = _check(_assessment(fit, ("history",)), "history")
    truth = laws.lc_oracle_node(frame, 2)
    found = dc.history_test(
        truth["labels"],
        truth["probabilities"],
        truth["x"],
        [False, True, False, False, True],
        np.random.default_rng(seed),
        draws=199,
        sequential=False,
    )
    return {
        "fitted": float(check.values["history_ratio[treatment[t=2]]"]),
        "oracle": float(found.statistic / found.null_mean),
    }


def t5e_met(rows: Sequence[Mapping[str, Any]]) -> bool:
    """T5(e): the fitted mean ratio is below 0.8 and the oracle's lies in [0.9, 1.1]."""
    fitted = float(np.mean([row["fitted"] for row in rows]))
    oracle = float(np.mean([row["oracle"] for row in rows]))
    return bool(fitted < 0.8 and 0.9 <= oracle <= 1.1)


# ---- T5(g): markov_order -----------------------------------------------------------------------


def markov_frame(n: int, seed: int) -> pd.DataFrame:
    """Three binary-``L`` nodes whose third treatment depends on ``L1``, two nodes back.

    ``L_t`` are independent fair coins, ``A1`` reads ``W`` only and ``A2`` reads ``L2``, so
    under ``markov_order=1`` the third node's window ``(W, L2, L3, A1, A2)`` is independent of
    ``L1``. ``P(A3 = 1 | window)`` is then a function of the binary ``L3`` alone, which an
    additive logistic model with an intercept fits exactly: the learner is correct given the
    window, and wrong given the full history, which holds ``L1``.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    lag = [rng.binomial(1, 0.5, n).astype(float) for _ in range(3)]
    a1 = rng.binomial(1, expit(-0.3 + 0.5 * w)).astype(float)
    a2 = rng.binomial(1, expit(-0.3 + 0.8 * lag[1])).astype(float)
    a3 = rng.binomial(1, expit(-1.5 + 0.8 * lag[2] + 3.0 * lag[0])).astype(float)
    y = 0.3 * w + 0.4 * sum(lag) + 0.5 * (a1 + a2 + a3) + rng.normal(size=n)
    return pd.DataFrame(
        {"W": w, "L1": lag[0], "A1": a1, "L2": lag[1], "A2": a2, "L3": lag[2], "A3": a3, "Y": y}
    )


@few_folds_allowed()
def markov_fit(n: int, seed: int) -> Any:
    """A cross-fitted GLM fit of :func:`markov_frame` under ``markov_order=1``."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean

    design = LongitudinalTreatment(
        outcome="Y",
        treatment=["A1", "A2", "A3"],
        baseline=["W"],
        time_varying=[["L1"], ["L2"], ["L3"]],
        markov_order=1,
    )
    frame = markov_frame(n, seed)
    return _quiet(
        lambda: (
            CausalStudy(frame, design=design)
            .identify(RegimeMean({"always": 1}))
            .estimate(
                outcome_learner=LinearRegression(),
                pseudo_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=1000),
                n_folds=2,
                q_bounds=(-10.0, 10.0),
                simultaneous=False,
                random_state=seed,
            )
        )
    )


def t5g_sample(seed: int, n: int = 1_000) -> dict[str, Any]:
    """One seed of T5(g): the family flag under the default window and under
    ``history_basis="full"``, with each reading's ``markov_order`` line."""
    fit = markov_fit(n, seed)
    window = _check(_assessment(fit, ("history",), random_state=seed), "history")
    full = _check(
        _assessment(fit, ("history",), random_state=seed, history_basis="full"), "history"
    )
    return {
        "window_flagged": bool(window.flagged),
        "full_flagged": bool(full.flagged),
        "window_line": bool("markov_order" in window.reading),
        "full_line": bool("history_basis='full'" in full.reading),
    }


def t5g_met(rows: Sequence[Mapping[str, Any]]) -> bool:
    """T5(g): the full history flags at least 0.9 of the seeds, the default window at most the
    99% upper bound for 5%, and every reading names the restriction."""
    count = len(rows)
    full = sum(bool(row["full_flagged"]) for row in rows)
    window = sum(bool(row["window_flagged"]) for row in rows)
    lines = all(row["window_line"] and row["full_line"] for row in rows)
    return bool(full >= 0.9 * count and window <= upper_99(count) and lines)


# ---- T5(i): sequential stopping gives the fixed-M flags ------------------------------------------

#: T5(i)'s two histories: continuous columns, and indicator columns where ties occur.
T5I_BASES = ("continuous", "indicator")


def six_nodes(seed: int, basis: str) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """A six-node family whose first node's fitted mechanism is the marginal rate."""
    rng = np.random.default_rng(seed)
    nodes = []
    for node in range(6):
        if basis == "indicator":
            x = rng.integers(0, 2, (300, 2)).astype(float)
        else:
            x = rng.normal(size=(300, 2))
        truth = expit(1.2 * x[:, 0] - 0.5)
        labels = (rng.random(300) < truth).astype(int)
        fitted = np.full(300, truth.mean()) if node == 0 else truth
        nodes.append((labels, np.column_stack([1 - fitted, fitted]), x))
    return nodes


def t5i_sample(basis: str, seed: int) -> dict[str, bool]:
    """One seed of T5(i): on one redraw stream per node, whether the sequential and fixed-``M``
    flags agree on every node, every flagged node ran to ``M``, and every stopped node reports
    ``(20 + E_L) / L``."""
    draws = dc.family_draws(6)
    threshold = LEVEL / 6
    agree = ran_to_m = reported = True
    flagged = False
    for labels, p, x in six_nodes(seed, basis):
        flags = [basis == "indicator"] * 2
        fixed = dc.history_test(
            labels, p, x, flags, np.random.default_rng(seed), draws=draws, sequential=False
        )
        sequential = dc.history_test(labels, p, x, flags, np.random.default_rng(seed), draws=draws)
        agree &= (fixed.pvalue <= threshold) == (sequential.pvalue <= threshold)
        if sequential.pvalue <= threshold:
            flagged = True
            ran_to_m &= not sequential.stopped
        if sequential.stopped:
            reported &= bool(
                np.isclose(sequential.pvalue, (20 + sequential.ties) / sequential.draws)
            )
    return {
        "agree": bool(agree),
        "ran_to_m": bool(ran_to_m),
        "reported": bool(reported),
        "flagged": flagged,
    }


def t5i_met(rows: Sequence[Mapping[str, Any]]) -> bool:
    """T5(i): agreement, the full run of every flagged node and the stopped report, on every
    seed."""
    return bool(rows) and all(row["agree"] and row["ran_to_m"] and row["reported"] for row in rows)


# ---- T6(c): the cumulative-ratio Hill reading ---------------------------------------------------

#: T6(c)'s policies at both nodes of LM: ``Scale(1.5)`` and ``Shift(0.5)``.
T6C_POLICIES = ("scale", "shift")
#: The tail index below which the reading says the largest cumulative ratios dominate.
HILL_LOW = 2.5


def lm_true_ratio(frame: pd.DataFrame, node: int, policy: str) -> np.ndarray:
    """LM's true node ratio ``g(d^{-1}(a) | h) / g(a | h) |d^{-1}'(a)|`` at the observed
    history, for ``Scale(1.5)`` (``d(a) = 1.5 a``) or ``Shift(0.5)``, both uncapped."""
    if policy == "shift":
        return laws.lm_oracle_ratio(frame, node, laws.LM_SHIFT)
    m1, m2 = laws.lm_means(frame)
    a = frame[f"A{node}"].to_numpy()
    m = m1 if node == 1 else m2
    c = 1.5
    return np.asarray(np.exp(0.5 * ((a - m) ** 2 - (a / c - m) ** 2)) / c)


def t6c_sample(policy: str, seed: int, n: int = 1_000) -> dict[str, Any]:
    """One seed of T6(c): the Hill index of LM's true cumulative ratio over its two nodes, read
    as the library reads it (every row is at risk on LM)."""
    rng = np.random.default_rng(seed)
    # LM's treatment process (laws.draw_lm without the outcome, which the ratio never reads).
    w1 = rng.normal(size=n)
    w2 = rng.binomial(1, 0.5, size=n).astype(float)
    a1 = 0.5 * w1 + 0.4 * w2 + rng.normal(size=n)
    l2 = 0.4 * a1 + 0.3 * w1 + rng.normal(size=n)
    a2 = 0.5 * l2 + 0.3 * a1 - 0.3 * w2 + rng.normal(size=n)
    frame = pd.DataFrame({"W1": w1, "W2": w2, "A1": a1, "L2": l2, "A2": a2})
    product = lm_true_ratio(frame, 1, policy) * lm_true_ratio(frame, 2, policy)
    index = dc.hill_tail_index(product)
    return {
        "index": None if index is None else float(index),
        "low": bool(index is not None and index < HILL_LOW),
    }


def t6c_met(policy: str, rows: Sequence[Mapping[str, Any]]) -> bool:
    """T6(c): ``Scale(1.5)`` reads low on at least 150 of 200 (0.75 of the run), ``Shift(0.5)``
    on at most 5 of 200 (0.025 of the run)."""
    low = sum(bool(row["low"]) for row in rows)
    if policy == "scale":
        return bool(low >= 0.75 * len(rows))
    return bool(low <= 0.025 * len(rows))


# ---- the registry -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Witness:
    """One witness at its declared count: one seed's function and the plan's criterion."""

    sample: Callable[[int], dict[str, Any]]
    count: int
    met: Callable[[Sequence[Mapping[str, Any]]], bool]
    seconds: float
    criterion: str


def _bind(function: Callable[..., Any], first: str) -> Callable[..., Any]:
    return lambda *args: function(first, *args)


#: Every witness the study runs, by name, at the plan's seed count (plan-C section 4).
WITNESSES: Mapping[str, Witness] = {
    "T4c": Witness(t4c_sample, 200, t4c_met, 0.6, "mean slope SE at least twice the slopes' SD"),
    **{
        f"T5a {case}": Witness(
            _bind(t5a_sample, case), 2_000, t5a_met, 0.05, "5% count in [76, 126] of 2,000"
        )
        for case in T5A_CASES
    },
    **{
        f"T5c {basis}": Witness(
            _bind(t5c_sample, basis),
            60,
            _bind(t5c_met, basis),
            1.5,
            "flagged in at least 54 of 60"
            if basis == "default"
            else "flagged at most at the 99% upper bound for 5% at 60",
        )
        for basis in T5C_BASES
    },
    "T5e": Witness(
        t5e_sample, 100, t5e_met, 1.5, "mean fitted S/S* below 0.8; oracle's in [0.9, 1.1]"
    ),
    "T5g": Witness(
        t5g_sample,
        60,
        t5g_met,
        1.0,
        "full history flags at least 54 of 60; the window at most the 99% bound for 5%",
    ),
    **{
        f"T5i {basis}": Witness(
            _bind(t5i_sample, basis), 200, t5i_met, 0.5, "flags agree on every seed"
        )
        for basis in T5I_BASES
    },
}


def witness_verdicts(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Each witness's criterion at its run's count: met, the count of rows and the criterion."""
    out: dict[str, Any] = {}
    for name, witness in WITNESSES.items():
        found = list(rows.get(name, ()))
        out[name] = {
            "met": witness.met(found) if found else None,
            "rows": len(found),
            "declared": witness.count,
            "criterion": witness.criterion,
        }
    return out
