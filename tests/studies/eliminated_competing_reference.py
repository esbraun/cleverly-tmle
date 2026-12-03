r"""The R ``lmtp`` comparator inputs of ``eliminated-competing-events``, from a seed alone (X91).

A reference-only run (``tests/canonical/regenerate.py --reference-only``) re-draws each paired
replicate of ``ltmle_time_varying`` from its seed and hands R everything the comparator needs.
Nothing here fits ``cleverly``.

**What the comparator computes.**  R ``lmtp`` 1.5.4 has no ``eliminate=``.  The prevented cause
enters it as censoring: the composite column ``Ccomp_t = 1{C_t = 1, D_t = 0}`` replaces
``C_t``, and the outcome after a death is missing, as after censoring.  With the within-node
order censoring, death, relapse, intervening on ``Ccomp`` is Young et al. (2020) g-formula (23),
the estimand ``eliminate=["death"]`` targets.  ``lmtp`` is not told about death at all
(``compete=NULL``).

**Why the two sides compute one number.**  The subject's nuisances are saturated cell means
(``CellMeans``, ``CellProbabilities``).  R gets the same:

``ratio__<plan>__<t>``
    The per-node density ratio ``1{A_t = d_t, C_t = 1, D_t = 0} / (g_t(d_t | H_t) c_t(H_t)
    e_t(H_t))``, where ``g_t``, ``c_t`` and ``e_t`` (no death given uncensored) are the
    sample's cell frequencies on the history ``(W, A1)`` at node 1 and ``(W, A1, L2)`` (with
    ``A2`` for ``c_2`` and ``e_2``) at node 2, among the units at risk.  That is the subject's
    saturated retention: censoring, then the prevented cause.  ``lmtp``'s supplied-ratio path
    (``lmtp_competing_adapter.R``) multiplies the columns downstream, as the subject does.
``shift__<plan>__<t>``
    The arm the plan assigns at node ``t`` on each unit's observed history (``L2`` missing reads
    as 0, which no estimate reads).
``Ccomp1``, ``Ccomp2``
    The composite censoring columns; ``R1`` and ``R2`` are missing after a death.

The outcome regressions are ``lmtp_saturated_learner.R``'s cell means, the R statement of
``CellMeans`` on the plan's followers: ``lmtp`` pools the rows at risk with the treatment columns
in the design, which changes no seen cell's mean, and an unseen cell (no follower with that
history, about one replicate in nine at node 2) predicts the followers' mean, as the subject's
follower fit does.  The runner names the followers before each fit.  With saturated regressions
and saturated ratios, both fluctuations solve their score at an update of zero, so the
estimate is the empirical g-formula and the standard error is the sample spread of one influence
curve on both sides.  The G1 gate (estimate and standard error within ``1e-6`` on every paired
replicate) therefore reads the eliminated recursion, its risk sets and its influence curve, and
carries **no** claim about the targeting step: that step is the one the ``canonical-ltmle-
competing`` comparator already pairs with ``lmtp`` on the same law.
``tests/unit/test_eliminated_competing_reference.py`` computes the same number in NumPy from
these columns and holds it equal to the committed subject fit, before any R run.

**Mutations** (declared, a smoke step each; ``CLEVERLY_X91_MUTATION``).  Each must move a G1
quantity by at least :data:`tests.studies.evidence.parity.MUTATION_FACTOR` tolerances, so the
gate can see the component it names:

``total_effect``
    ``lmtp`` fits the total effect instead: ``compete=D``, the plain censoring columns, and
    ratios without the death factor.  Moves the estimate (the prevented cause matters).
``drop_death_factor``
    The composite columns stay, but the node-2 ratio omits ``e_2``.  The estimate cannot move
    (the regressions are saturated); the standard error must.  Node 1 keeps ``e_1``: without it
    the first-node ratio averages 0.56 to 0.75, and the adapter's first-node screen (mean within
    five standard errors of one), which runs outside any stage, would stop the run before it
    wrote a parity table.

The runner brief (plans ``X91-A-lmtp-brief.md``, stage 1) runs each mutation as a
``--reference-prefix`` smoke and reads its ``parity.csv``.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

from tests import discrete_law_competing as competing
from tests.studies import eliminated_competing_law as law
from tests.studies.evidence.parity import ReferenceSample
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.seeds import replicate_seed

#: The plans and horizons R fits, in the order it reports them.
PLANS: tuple[str, ...] = tuple(law.TV_REGIMENS)
#: The mutation environment variable, and the declared mutations.
MUTATION_ENV = "CLEVERLY_X91_MUTATION"
MUTATIONS = {"none": 0, "total_effect": 1, "drop_death_factor": 2}
#: A study module's ``REFERENCE_ENVIRONMENT``.
ENVIRONMENT = {MUTATION_ENV: "none"}
#: ``lmtp``'s prediction clip before its logistic fluctuation.  The saturated learner leaves it to
#: ``lmtp``; on the replicates with a sparse node-2 cell whose relapse mean is 0 or 1 it moves the
#: estimate by at most about 2.7e-7, inside G1 (``tests/unit/test_eliminated_competing_reference.py``).
Q_BOUNDS = (1e-5, 1.0 - 1e-5)


def mutation() -> str:
    """The declared mutation this process writes, from :data:`MUTATION_ENV`."""
    name = os.environ.get(MUTATION_ENV, "none") or "none"
    if name not in MUTATIONS:
        raise ValueError(f"{MUTATION_ENV}={name!r} is not a declared mutation: {sorted(MUTATIONS)}")
    return name


def _column(frame: pd.DataFrame, name: str) -> np.ndarray:
    return frame[name].to_numpy(dtype=float)


def _is(values: np.ndarray, level: float) -> np.ndarray:
    """``values == level`` with a missing value reading False."""
    return np.nan_to_num(values, nan=-1.0) == level


def _cell_rate(keys: np.ndarray, numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Per row, ``sum(numerator) / sum(denominator)`` over the rows sharing its key.

    Rows outside ``denominator`` get their own key's rate too (0 where the key has no
    denominator row); a caller multiplies them by a zero indicator.
    """
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    top = np.bincount(inverse, weights=numerator.astype(float))
    bottom = np.bincount(inverse, weights=denominator.astype(float))
    rate = np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0)
    return rate[inverse]


def arms(frame: pd.DataFrame, plan: str) -> np.ndarray:
    """``(n, 2)`` arm the plan assigns at each node on each unit's observed history."""
    node1, node2 = competing.REGIMEN_ARMS[plan]
    w = _column(frame, "W").astype(int)
    l2 = np.nan_to_num(_column(frame, "L2")).astype(int)
    if np.ndim(node1) != 0:  # pragma: no cover - every plan of the law is constant at node 1
        raise ValueError(f"plan {plan!r} is not constant at node 1")
    first = np.full(w.shape, int(node1))
    if np.ndim(node2) == 0:
        second = np.full(w.shape, int(node2))
    else:
        second = np.asarray(node2)[w, l2].astype(int)
    return np.column_stack([first, second])


def ratios(
    frame: pd.DataFrame,
    plan: str,
    *,
    death_factor: bool,
    composite: bool,
    first_death_factor: bool | None = None,
) -> np.ndarray:
    """``(n, 2)`` per-node ratio of ``plan`` from the sample's saturated cell frequencies.

    ``composite`` removes a death from the followed path (the eliminated estimand); without it a
    death keeps its node (the total effect, where the next node is not reached).
    ``death_factor`` divides by the no-death frequency ``e_t``; only the eliminated estimand
    with it is the subject's retention.  ``first_death_factor`` overrides it at node 1.
    """
    first_death_factor = death_factor if first_death_factor is None else first_death_factor
    w, a1, c1 = (_column(frame, name) for name in ("W", "A1", "C1"))
    d1, l2, a2 = (_column(frame, name) for name in ("D1", "L2", "A2"))
    c2, d2 = _column(frame, "C2"), _column(frame, "D2")
    assigned = arms(frame, plan)
    every = np.ones(len(frame), dtype=bool)

    # Node 1: every unit is at risk.
    keys_w = w[:, None]
    keys_wa = np.column_stack([w, a1])
    on1 = a1 == assigned[:, 0]
    g1 = _cell_rate(keys_w, on1, every)
    kept1 = _is(c1, 1.0)
    c_1 = _cell_rate(keys_wa, kept1, every)
    alive1 = kept1 & ~_is(d1, 1.0)
    e_1 = _cell_rate(keys_wa, alive1, kept1)
    stays1 = on1 & (alive1 if composite else kept1)
    denominator1 = g1 * c_1 * (e_1 if first_death_factor else 1.0)
    first = np.where(stays1, 1.0 / np.where(stays1, denominator1, 1.0), 0.0)

    # Node 2: the units that reached it (uncensored and event-free at node 1).
    reached = ~np.isnan(a2)
    l2_ = np.nan_to_num(l2)
    a2_ = np.nan_to_num(a2)
    keys_wal = np.column_stack([w, a1, l2_])
    keys_wala = np.column_stack([w, a1, l2_, a2_])
    on2 = reached & (a2_ == assigned[:, 1])
    g2 = _cell_rate(keys_wal, on2, reached)
    kept2 = reached & _is(c2, 1.0)
    c_2 = _cell_rate(keys_wala, kept2, reached)
    alive2 = kept2 & ~_is(d2, 1.0)
    e_2 = _cell_rate(keys_wala, alive2, kept2)
    stays2 = on2 & (alive2 if composite else kept2)
    denominator2 = g2 * c_2 * (e_2 if death_factor else 1.0)
    second = np.where(stays2, 1.0 / np.where(stays2, denominator2, 1.0), 0.0)
    return np.column_stack([first, second])


def composite_columns(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """``Ccomp_t`` and the relapse indicators with a death read as censoring."""
    out: dict[str, np.ndarray] = {}
    for t in (1, 2):
        c, d, r = (_column(frame, f"{name}{t}") for name in ("C", "D", "R"))
        reached = ~np.isnan(c)
        composite = np.where(reached, (_is(c, 1.0) & ~_is(d, 1.0)).astype(float), np.nan)
        out[f"Ccomp{t}"] = composite
        out[f"Rcomp{t}"] = np.where(_is(composite, 1.0), r, np.nan)
    return out


def columns(frame: pd.DataFrame, name: str | None = None) -> dict[str, Any]:
    """Every column R reads beside the data: ratios and shifts of each plan, and the design."""
    name = mutation() if name is None else name
    out: dict[str, Any] = dict(composite_columns(frame))
    for plan in PLANS:
        ratio = ratios(
            frame,
            plan,
            death_factor=name == "none",
            composite=name != "total_effect",
            first_death_factor=name != "total_effect",
        )
        assigned = arms(frame, plan)
        for t in (1, 2):
            out[f"ratio__{plan}__{t}"] = ratio[:, t - 1]
            out[f"shift__{plan}__{t}"] = assigned[:, t - 1]
    out["design__mutation"] = np.full(len(frame), MUTATIONS[name])
    return out


def sample(record: StudyRecord, scenario: str, n: int, replicate: int) -> ReferenceSample:
    """One replicate's comparator input, from the record's own seed stream."""
    seed = replicate_seed(record, scenario, replicate)
    frame = law.tv_sample(n, seed)
    data = frame.loc[:, ["W", "A1", "C1", "R1", "D1", "L2", "A2", "C2", "R2", "D2"]]
    held: dict[str, Any] = {name: data[name].to_numpy(dtype=float) for name in data.columns}
    held.update(columns(frame))
    truths = {name: float(law.TV_TRUTH[name]) for name in law.TV_ESTIMANDS}
    return ReferenceSample(pd.DataFrame(held), truths)
