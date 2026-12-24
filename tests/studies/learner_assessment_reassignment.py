"""Declared design of the X130 Part A3 study of the ``reassignment`` check (not yet registered).

The subject is the fail-only verdict of :func:`cleverly.validation.refute`'s ``reassignment``
test (and of ``result.diagnostics.learners()``'s check of that name): on each sample it reads
bias, SE ratio and coverage against the exact truth of a law built from the sample, and reports a
confident fail or nothing. The study checks, on known laws, that the verdict fails a pipeline
known to be wrong and rarely fails a valid one (X130 plan A3, rev A3-6, sections 6 and 8, plans
repository). It follows the pilot, whose per-sample rows and gates are committed under
``tests/canonical/reassignment_pilot``, and re-reads the same pipelines at larger counts.

**The laws.** L1 (continuous) and L2 (binary, ``c1 = 0.5``), from
:mod:`tests.studies._learner_assessment_laws`, unchanged.

**The pipelines.** P-mis and P-ins are the declared ones. P-qg is P-par's outcome learner on
L1's basis with P-mis's main-terms propensity. P-ok2 is P-ok's outcome Super Learner with a
depth-2, 100-round booster propensity. P-ok3 adds P-qg's outcome learner to P-ok2's Super Learner
(class-holding). P-ok4 is P-ok's outcome Super Learner with an early-stopping booster propensity
(flexible on both sides). P-ok is not declared (:data:`OMISSIONS`).

**Cells.** Each arm reads one sample per index from its own seed block, with the tool as shipped
(``ReassignmentLaw()`` defaults, ``R = 400``):

- R1, continuous verdicts, L1 at ``n = 1000`` and ``4000``: P-mis (G1, G4), P-qg (G3, c2) and
  P-ok2 (G2). At ``n = 4000`` P-ok4 is a second witness (G2), so that the continuous size claim
  there does not rest on P-qg alone if P-ok2 does not enter.
- R2, binary verdicts, L2 at ``n = 4000``: P-mis (B1, B4), P-ok3 and P-ok4 (B2), P-qg (B3). L2 at
  ``n = 1000`` gates P-qg (B5). P-mis there, and both at ``n = 2000``, are printed.
- R3, the SE-ratio verdict: P-ins on L1 at ``n = 1000`` (S6). A binary P-ins arm is not declared
  (:data:`OMISSIONS`).
- R4, controls: (c1) P-mis read with the generated propensity forced to cross-fitted main terms,
  on every gated P-mis cell, must fail its detection rules; (c2) P-qg's R1 fits read without the
  withheld variance must exceed the false-alarm cap.

**What a false alarm is (F2).** A false-alarm gate counts the samples on which the user would
see ``passed is False``: any of the three readings wholly outside its band. An SE-ratio reading
is left out only for a witness whose entry shows its true SE ratio outside the band, where a fail
is correct. The rules read each place from its interval and not from ``carries``: the run
measures the verdict over the scope it will register (:data:`REGISTERED_SCOPE`: gaussian ``n``
from 1000 to 4000, binomial ``n = 4000``), which is wider than the pilot rows' (gaussian ``n =
1000``). :data:`CITED_CELLS` names the arms each family's rows will cite, every one inside its
scope; B5 guards the binomial claim from ``n = 1000`` and is cited by no row. Each row's ``passed`` as shipped is printed
beside the count.

**Withheld and failed samples (F3, F8).** A sample with a failed refit has every verdict withheld
by the tool, and a sample whose task raised is recorded with ``status: "error"``. Both count
against the claim: as a fail in a false-alarm gate, as a miss in a detection gate and in S6, and
as a hit in c1. In c2 an error row has no plain reading and is not a fail. Every arm prints both
counts. An error row is final: a retry needs a fresh declaration.

**Caps and the family-wise level (F9, F11).** Each rule reads its cap and minimum from its arm's
declared count, and gives ``passed=None`` with ``"incomplete: k of N"`` unless the indices present
are exactly ``range(count)``. The nine false-alarm gates (G2 and G3 at both sizes, G2's second
witness at 4000, both B2 witnesses, B3 and B5) must all pass with probability at least
:data:`FAMILY_LEVEL` when every valid pipeline false-alarms at :data:`FALSE_ALARM_RATE` per
sample, so each cap is the smallest with ``P(Binomial(count, rate) <= cap) >= 0.95 ** (1/9)``:
5 of 80 and 7 of 120. Their one-sided 95% CP upper bounds at the cap are 0.127 and 0.107.
P(all nine gates pass), from :func:`family_wise_pass`:

=========================  ======  ======  ======  ======
per-sample false-alarm      0.01    0.02    0.03    0.05
=========================  ======  ======  ======  ======
P(all nine gates pass)      0.999   0.962   0.752   0.096
continuous (five gates)     0.999   0.978   0.852   0.275
binary (four gates)         1.000   0.983   0.882   0.348
=========================  ======  ======  ======  ======

The pilot read no false alarm in any witness arm. Detection needs 21 of 30 (CP lower 0.506): at
the pilot's L2 rate of 28 of 30 it passes with probability above 0.9999. S6 needs 21 of 30 P-ins
readings below the band: at a true rate of 0.9 (the pilot read 10 of 10) it passes with
probability 0.9995. A cap still rejects a bad witness: at a 10% false-alarm rate a count of 80
exceeds 5 with probability 0.82, and a count of 120 exceeds 7 with probability 0.92.

**When a rule fails (F11).** :data:`CONSEQUENCES` names, for each rule, the verdict rows it takes
away and what the docs then claim, and :func:`claims` names the witnesses each type's size claim
rests on. A red rule is a defect suspect until diagnosed. No threshold, count, law, pipeline or
seed moves after a verdict is seen; a fix re-runs under a fresh declaration.

**Entry.** Before any arm at L1 ``n = 4000``, direct simulations (``R = 2000``) of P-ok2, P-ok4,
P-qg and P-mis there, and of P-mis on L2 at ``n = 2000``. A witness enters when its bias and
coverage intervals lie inside the bands; one that does not enter has its arm withheld and its
claim narrowed (Q7). An entry with an error chunk does not enter. P-mis's entries give G4's
reference at 4000 and the printed detection fraction at L2 ``n = 2000``. The other cells' entries
are the pilot's (:data:`RECORDED_ENTRIES`).

**Provenance (F12).** ``run`` writes ``manifest.json`` first: the library commit, the package
versions, the module hashes, the command and the CPU count. A resume whose provenance differs
stops.

Run (after the design review), in one directory, or in ``N`` shards on separate machines and
then combined::

    OMP_NUM_THREADS=1 PYTHONPATH=. python -m tests.studies.learner_assessment_reassignment \\
        run --out <dir> --jobs <cores> [--shard K/N]
    PYTHONPATH=. python -m tests.studies.learner_assessment_reassignment \\
        combine --out <dir> <shard dir 0> ... <shard dir N-1>

:func:`shard_plan` splits the tasks by declared seconds and keeps each entry with the arm it
gates, so no shard waits on another; ``plan --shards N`` prints each shard's CPU-hours. A run
directory holds ``manifest.json``, one ``<entry>.jsonl`` per entry (a row per 100-draw chunk) and
one ``<arm>.jsonl`` per arm (a row per sample). A restart reruns the same command on the same
directory: it repairs a cut last line and runs only the chunks and samples not yet written.

``smoke`` fits one tiny sample per pipeline from the smoke stream and prints the measured
seconds per fit and the budget they imply; it never touches a declared seed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from cleverly.validation._interpretation import CalibrationScope, FitConfiguration
from cleverly.validation._readings import EquivalenceBands, band_readings
from tests.studies import _learner_assessment_laws as laws
from tests.studies._learner_assessment_rules import clopper_pearson_bounds, direct_status
from tests.studies.evidence.registry import ROOT

#: The study's seed root. Every declared sample, entry draw and refit seed derives from it.
SEED = 20271306
#: L2's slope ``c1``, as phase 0 chose.
SLOPE = 0.5
#: Draws per reassignment sample (the tool's calibrated minimum), and per entry simulation.
DRAWS = 400
ENTRY_DRAWS = 2_000
ENTRY_CHUNK = 100
#: The per-sample false-alarm rate at which every false-alarm gate must pass together with at
#: least :data:`FAMILY_LEVEL`.
FALSE_ALARM_RATE = 0.02
FAMILY_LEVEL = 0.95
#: Detection and S6 need at least this share of their arm's declared count (21 of 30).
DETECT_SHARE = 0.7
BANDS = EquivalenceBands()

#: Each band as an interval, for the entry rule.
BANDS_FOR: Mapping[str, tuple[float, float]] = {
    "bias": (-BANDS.bias, BANDS.bias),
    "se_ratio": (BANDS.se_ratio[0], BANDS.se_ratio[1]),
    "coverage": (BANDS.coverage[0], BANDS.coverage[1]),
}
READINGS = ("bias", "se_ratio", "coverage")

DECLARED = "declared"
SMOKE = "smoke"
STREAMS = (DECLARED, SMOKE)

#: Seed ranges that earlier X130 runs used as plain integers: sketches and phase 0 (below
#: 1,000,000, for example 501 to 512 and 610,000 to 610,199), review 2 (8,100,000 to 8,100,600),
#: and the pilot's streams and probes (9,100,000 to 9,999,999). No declared seed falls in one.
PRIOR_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (0, 1_000_000),
    (8_100_000, 8_100_601),
    (9_100_000, 10_000_000),
)

#: Plan-level choices the study does not take, with the reason (F10, F19).
OMISSIONS: Mapping[str, str] = {
    "P-ok": (
        "not declared: its 'yours' is the always-chosen pairwise member, so the blind note covers "
        "every sample and its bias reading cannot see its outcome model; the pilot printed it "
        "(C-P-ok), and the unit tests check the blind note's wiring. Plan section 8's P-ok "
        "fidelity line is therefore not printed."
    ),
    "binary P-ins": (
        "not declared: S6 licenses the binary SE-ratio verdict from the continuous P-ins arm "
        "only. A printed P-ins arm on L2 at n = 4000 would give binary SE-short detection a "
        "reading; it is a plan-level choice left to the plan."
    ),
}


# ---- pipelines ---------------------------------------------------------------------------------


def _p_qg(binary: bool, n: int, seed: int) -> tuple[Any, Any]:
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer

    final = LogisticRegression(C=100.0, max_iter=5000) if binary else LinearRegression()
    outcome = make_pipeline(FunctionTransformer(laws._l1_basis), final)
    return outcome, LogisticRegression(max_iter=2000)


def _booster(seed: int, *, early: bool) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier

    if early:
        return HistGradientBoostingClassifier(
            max_depth=2,
            max_iter=1000,
            learning_rate=0.1,
            min_samples_leaf=40,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=seed,
        )
    return HistGradientBoostingClassifier(
        max_depth=2,
        max_iter=100,
        learning_rate=0.1,
        min_samples_leaf=40,
        early_stopping=False,
        random_state=seed,
    )


def _p_ok2(binary: bool, n: int, seed: int) -> tuple[Any, Any]:
    outcome, _ = laws._p_ok(binary, n, seed)
    return outcome, _booster(seed, early=False)


def _p_ok3(binary: bool, n: int, seed: int) -> tuple[Any, Any]:
    from cleverly import SuperLearner

    library = [*laws._p_ok(binary, n, seed)[0].library, ("basis", _p_qg(binary, n, seed)[0])]
    return SuperLearner(library=library, n_folds=3, random_state=seed), _booster(seed, early=False)


def _p_ok4(binary: bool, n: int, seed: int) -> tuple[Any, Any]:
    outcome, _ = laws._p_ok(binary, n, seed)
    return outcome, _booster(seed, early=True)


PIPELINES: Mapping[str, laws.Pipeline] = {
    **{name: laws.PIPELINES[name] for name in ("P-ok", "P-mis", "P-ins")},
    "P-qg": laws.Pipeline("P-qg", _p_qg, cross_fit=True),
    "P-ok2": laws.Pipeline("P-ok2", _p_ok2, cross_fit=True),
    "P-ok3": laws.Pipeline("P-ok3", _p_ok3, cross_fit=True),
    "P-ok4": laws.Pipeline("P-ok4", _p_ok4, cross_fit=True),
}


# ---- the declaration ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    """One arm: ``count`` samples of ``law`` at ``n`` from ``block``, read by the tool.

    Parameters
    ----------
    name : str
        The arm's label, also its output file's stem.
    law : str
        ``"L1"`` or ``"L2"``.
    n : int
        Rows per sample.
    pipeline : str
        A key of :data:`PIPELINES`.
    block : str
        The seed block; arms that share one read the same samples.
    count : int
        Samples.
    mode : str
        ``"selected"`` (the tool's default law) or ``"main"`` (the propensity forced to
        cross-fitted main terms, control c1).
    """

    name: str
    law: str
    n: int
    pipeline: str
    block: str
    count: int
    mode: str = "selected"


def _arm(law: str, n: int, pipeline: str, count: int, *, mode: str = "selected") -> Arm:
    cell = f"{law}-{n}"
    block = f"{cell}-{pipeline}"
    suffix = "" if mode == "selected" else f"-{mode}"
    return Arm(f"{cell}-{pipeline}{suffix}", law, n, pipeline, block, count, mode)


#: A witness arm's count, and a P-qg arm's (P-qg is cheap, so it buys the family its slack).
WITNESS_COUNT = 80
QG_COUNT = 120

ARMS: tuple[Arm, ...] = (
    # R1, continuous verdicts
    _arm("L1", 1_000, "P-mis", 30),
    _arm("L1", 1_000, "P-qg", QG_COUNT),
    _arm("L1", 1_000, "P-ok2", WITNESS_COUNT),
    _arm("L1", 4_000, "P-mis", 30),
    _arm("L1", 4_000, "P-qg", QG_COUNT),
    _arm("L1", 4_000, "P-ok2", WITNESS_COUNT),
    _arm("L1", 4_000, "P-ok4", WITNESS_COUNT),
    # R2, binary verdicts at the gated sizes, and the printed size
    _arm("L2", 4_000, "P-mis", 30),
    _arm("L2", 4_000, "P-qg", QG_COUNT),
    _arm("L2", 4_000, "P-ok3", WITNESS_COUNT),
    _arm("L2", 4_000, "P-ok4", WITNESS_COUNT),
    _arm("L2", 1_000, "P-mis", 30),
    _arm("L2", 1_000, "P-qg", QG_COUNT),
    _arm("L2", 2_000, "P-mis", 30),
    _arm("L2", 2_000, "P-qg", 30),
    # R3, the SE-ratio verdict
    _arm("L1", 1_000, "P-ins", 30),
    # R4, c1: P-mis's own samples, its propensity forced to main terms
    _arm("L1", 1_000, "P-mis", 30, mode="main"),
    _arm("L1", 4_000, "P-mis", 30, mode="main"),
    _arm("L2", 4_000, "P-mis", 30, mode="main"),
)
ARMS_BY_NAME: Mapping[str, Arm] = {arm.name: arm for arm in ARMS}


@dataclass(frozen=True)
class Entry:
    """A direct simulation of one pipeline on the real law (``ENTRY_DRAWS`` draws).

    Parameters
    ----------
    law : str
        ``"L1"`` or ``"L2"``.
    n : int
        Rows per draw.
    pipeline : str
        A key of :data:`PIPELINES`.
    """

    law: str
    n: int
    pipeline: str

    @property
    def name(self) -> str:
        """The entry's label."""
        return f"entry-{self.law}-{self.n}-{self.pipeline}"


#: Entries this study runs first (Q7): the L1 ``n = 4000`` witnesses and false-alarm pipeline,
#: P-mis's true bias there for G4, and P-mis's true bias on L2 at ``n = 2000`` for the printed
#: detection fraction.
ENTRIES: tuple[Entry, ...] = (
    Entry("L1", 4_000, "P-ok2"),
    Entry("L1", 4_000, "P-ok4"),
    Entry("L1", 4_000, "P-qg"),
    Entry("L1", 4_000, "P-mis"),
    Entry("L2", 2_000, "P-mis"),
)

#: The pilot's recorded entries (``R = 2000``): ``(pipeline, law, n) -> (bias, SE-ratio lower,
#: SE-ratio upper)``, bias in SD units. Each entered; the SE-ratio interval decides whether the
#: pipeline's SE-ratio fails count as false alarms. P-mis's biases are phase 0's.
RECORDED_ENTRIES: Mapping[tuple[str, str, int], tuple[float, float, float]] = {
    ("P-ok2", "L1", 1_000): (0.116, 0.941, 1.002),
    ("P-qg", "L1", 1_000): (-0.046, 0.907, 0.967),
    ("P-ok3", "L2", 4_000): (0.053, 0.885, 0.942),
    ("P-ok4", "L2", 4_000): (0.115, 0.946, 1.008),
    ("P-qg", "L2", 4_000): (0.022, 0.907, 0.964),
    ("P-qg", "L2", 1_000): (-0.002, 0.896, 0.954),
}
#: P-mis's true bias (SD) where it is known before the run (phase 0).
PMIS_BIAS: Mapping[tuple[str, int], float] = {
    ("L1", 1_000): 1.62,
    ("L2", 1_000): 0.68,
    ("L2", 4_000): 1.19,
}


def _scope(family: str, n_min: int, n_max: int, covariates: float) -> CalibrationScope:
    return CalibrationScope(
        methods=frozenset({"TMLE"}),
        estimand_kinds=frozenset({"ate"}),
        outcome_families=frozenset({family}),
        treatment_kinds=frozenset({"discrete"}),
        in_sample_adaptive=False,
        coarsened=False,
        cross_fitting=frozenset({f"folds={laws.N_FOLDS}"}),
        inference=frozenset({"influence_curve"}),
        known_mechanism=frozenset({False}),
        arms=frozenset({2}),
        replicates=frozenset({DRAWS}),
        nodes=frozenset({None}),
        weighted=frozenset({False}),
        targets=frozenset({None}),
        procedures=frozenset({None}),
        targeting_schemes=frozenset({"pooled"}),
        n_min=n_min,
        n_max=n_max,
        covariates_per_row_max=covariates,
    )


#: The scope each family's registry rows will claim if every rule holds (review 2, R1). The
#: binomial family has detection at ``n = 4000`` only, so its scope is that size; the binomial
#: event-count bound is set at registration to the smallest count the cited cells record, which
#: only the run knows.
REGISTERED_SCOPE: Mapping[str, CalibrationScope] = {
    "gaussian": _scope("gaussian", 1_000, 4_000, 6 / 1_000),
    "binomial": _scope("binomial", 4_000, 4_000, 6 / 4_000),
}
#: The arms each family's rows will cite, by cell kind. Each lies inside its family's scope.
CITED_CELLS: Mapping[str, Mapping[str, tuple[str, ...]]] = {
    "gaussian": {
        "size": (
            "L1-1000-P-ok2",
            "L1-1000-P-qg",
            "L1-4000-P-ok2",
            "L1-4000-P-ok4",
            "L1-4000-P-qg",
        ),
        "power": ("L1-1000-P-mis", "L1-4000-P-mis"),
    },
    "binomial": {
        "size": ("L2-4000-P-ok3", "L2-4000-P-ok4", "L2-4000-P-qg"),
        "power": ("L2-4000-P-mis",),
    },
}
#: The standard-error ratio's power cell, cited by both families' ``se_ratio_band`` rows as in
#: the pilot. It is in-sample by design (it shows the reading detects an understated SE), so it
#: lies outside both scopes; the rows' other power cells cover the scope.
SE_RATIO_POWER_CELL = "L1-1000-P-ins"
#: Gates that can withdraw a family's rows but lie outside its scope, so no row cites them: B5
#: guards the binomial claim at ``n = 1000`` (CONSEQUENCES), where binary detection is unmeasured.
GUARD_ARMS: tuple[str, ...] = ("L2-1000-P-qg",)


def cell_configuration(arm_name: str, min_event_count: int | None = None) -> FitConfiguration:
    """The configuration a fit of ``arm_name``'s pipeline records, for scope checks."""
    arm = ARMS_BY_NAME[arm_name]
    in_sample = not PIPELINES[arm.pipeline].cross_fit
    return FitConfiguration(
        method="TMLE",
        estimand_kind="ate",
        outcome_family="gaussian" if arm.law == "L1" else "binomial",
        treatment_kind="discrete",
        learners=(),
        cross_fitting="off" if in_sample else f"folds={laws.N_FOLDS}",
        inference="influence_curve",
        known_mechanism=False,
        n=arm.n,
        covariates_per_row=len(laws.COVARIATES) / arm.n,
        min_event_count=min_event_count,
        clusters=None,
        arms=2,
        replicates=DRAWS,
        nodes=None,
        targeting="pooled",
        weighted=False,
        target=None,
        procedure=None,
        in_sample_adaptive=in_sample,
    )


@dataclass(frozen=True)
class Rule:
    """One gate of the study.

    Parameters
    ----------
    name : str
        ``"G1"`` to ``"G4"``, ``"B1"`` to ``"B5"``, ``"S6"``, ``"c1"`` or ``"c2"``, with its cell.
    kind : str
        ``"detect"``, ``"keep"``, ``"false_alarm"``, ``"se_ratio"``, ``"c1"`` or ``"c2"``.
    arms : tuple of str
        The arms it reads; the first is the one it gates.
    family : str
        The outcome family whose verdict rows it bears on, or ``"both"``.
    """

    name: str
    kind: str
    arms: tuple[str, ...]
    family: str


def _rules() -> tuple[Rule, ...]:
    rules: list[Rule] = []
    for n in (1_000, 4_000):
        cell = f"L1-{n}"
        rules += [
            Rule(f"G1 {cell}", "detect", (f"{cell}-P-mis",), "gaussian"),
            Rule(f"G2 {cell}", "false_alarm", (f"{cell}-P-ok2",), "gaussian"),
        ]
        if n == 4_000:
            rules.append(Rule(f"G2 {cell} P-ok4", "false_alarm", (f"{cell}-P-ok4",), "gaussian"))
        rules += [
            Rule(f"G3 {cell}", "false_alarm", (f"{cell}-P-qg",), "gaussian"),
            Rule(f"G4 {cell}", "keep", (f"{cell}-P-mis",), "gaussian"),
            Rule(f"c1 {cell}", "c1", (f"{cell}-P-mis-main",), "gaussian"),
            Rule(f"c2 {cell}", "c2", (f"{cell}-P-qg",), "gaussian"),
        ]
    rules += [
        Rule("B1 L2-4000", "detect", ("L2-4000-P-mis",), "binomial"),
        Rule("B2 L2-4000 P-ok3", "false_alarm", ("L2-4000-P-ok3",), "binomial"),
        Rule("B2 L2-4000 P-ok4", "false_alarm", ("L2-4000-P-ok4",), "binomial"),
        Rule("B3 L2-4000", "false_alarm", ("L2-4000-P-qg",), "binomial"),
        Rule("B4 L2-4000", "keep", ("L2-4000-P-mis",), "binomial"),
        Rule("B5 L2-1000", "false_alarm", ("L2-1000-P-qg",), "binomial"),
        Rule("c1 L2-4000", "c1", ("L2-4000-P-mis-main",), "binomial"),
        Rule("S6", "se_ratio", ("L1-1000-P-ins",), "both"),
    ]
    return tuple(rules)


RULES: tuple[Rule, ...] = _rules()
RULES_BY_NAME: Mapping[str, Rule] = {rule.name: rule for rule in RULES}
FALSE_ALARM_RULES: tuple[Rule, ...] = tuple(rule for rule in RULES if rule.kind == "false_alarm")
#: Each false-alarm cap's own pass level, so that all of them pass with :data:`FAMILY_LEVEL`.
GATE_LEVEL = FAMILY_LEVEL ** (1.0 / len(FALSE_ALARM_RULES))


def false_alarm_cap(count: int, rate: float = FALSE_ALARM_RATE, level: float = GATE_LEVEL) -> int:
    """The smallest cap ``c`` at which ``P(Binomial(count, rate) <= c) >= level``."""
    cap = 0
    while stats.binom.cdf(cap, count, rate) < level:
        cap += 1
    return cap


def detect_minimum(count: int) -> int:
    """The fewest hits of ``count`` that detection and S6 accept (21 of 30)."""
    return math.ceil(DETECT_SHARE * count - 1e-9)


def family_wise_pass(rate: float, family: str | None = None) -> float:
    """P(every false-alarm gate passes) when each valid pipeline false-alarms at ``rate``.

    The arms are independent samples, so this is the product of each gate's binomial pass
    probability at its declared count and cap. ``family`` restricts it to one type's gates.
    """
    probability = 1.0
    for rule in FALSE_ALARM_RULES:
        if family is not None and rule.family != family:
            continue
        count = ARMS_BY_NAME[rule.arms[0]].count
        probability *= float(stats.binom.cdf(false_alarm_cap(count), count, rate))
    return probability


def _consequences() -> dict[str, str]:
    words = {"gaussian": "continuous", "binomial": "binary"}
    out: dict[str, str] = {}
    for rule in RULES:
        kind = words.get(rule.family, "")
        if rule.kind == "false_alarm":
            out[rule.name] = (
                f"withdraws the {kind} bias_band, se_ratio_band and coverage_band rows: the "
                f"user-visible false-fail rate of {rule.arms[0]} is not controlled, and the docs "
                f"quote no {kind} false-alarm share"
            )
        elif rule.kind == "detect":
            out[rule.name] = (
                f"withdraws the {kind} bias_band and coverage_band rows, which then lack a power "
                f"cell that held, and the docs claim no {kind} detection"
            )
        elif rule.kind == "keep":
            out[rule.name] = (
                f"withdraws no row; the docs quote no mean-reading fraction for {rule.arms[0]}"
            )
        elif rule.kind == "se_ratio":
            out[rule.name] = (
                "withdraws the se_ratio_band rows of both types, and the docs claim no SE-ratio "
                "detection"
            )
        else:
            out[rule.name] = (
                f"voids the {kind} study: the control did not show its effect, so no {kind} "
                "row is registered and the design returns to review (plan section 6)"
            )
    return out


#: What each rule's failure takes away (F11).
CONSEQUENCES: Mapping[str, str] = _consequences()

#: Measured seconds per fit (plan A3 section 6's CPU estimate and cell B's restart). P-ok2 and
#: P-ok4 on L1 at ``n = 4000`` are assumed at 3 s, as section 8 states for P-ok2. The smoke
#: re-measures them.
FIT_SECONDS: Mapping[tuple[str, str, int], float] = {
    ("P-ok2", "L1", 1_000): 1.9,
    ("P-ok2", "L1", 4_000): 3.0,
    ("P-ok4", "L1", 4_000): 3.0,
    ("P-ok3", "L2", 4_000): 2.05,
    ("P-ok4", "L2", 4_000): 2.16,
    ("P-ins", "L1", 1_000): 1.0,
}
#: P-mis and P-qg, any law and size (the pilot measured 0.035 to 0.1 s).
CHEAP_FIT_SECONDS = 0.1
#: Per sample, the user's fit, the selection and the reference AIPW, by ``n`` (pilot smoke; the
#: 4000-row figure is the upper end of 7 to 10 s).
SAMPLE_OVERHEAD_SECONDS: Mapping[int, float] = {1_000: 3.5, 2_000: 6.0, 4_000: 10.0}


def fit_seconds(
    pipeline: str, law: str, n: int, measured: Mapping[tuple[str, str, int], float] | None = None
) -> float:
    """Seconds per fit of ``pipeline`` on ``law`` at ``n``."""
    table = {**FIT_SECONDS, **(measured or {})}
    return table.get((pipeline, law, n), CHEAP_FIT_SECONDS)


def budget(
    measured: Mapping[tuple[str, str, int], float] | None = None,
    overhead: Mapping[int, float] | None = None,
) -> dict[str, float]:
    """CPU-hours of each arm and entry, and their ``"total"``, at the given per-fit seconds."""
    per_sample = {**SAMPLE_OVERHEAD_SECONDS, **(overhead or {})}
    hours: dict[str, float] = {}
    for arm in ARMS:
        seconds = fit_seconds(arm.pipeline, arm.law, arm.n, measured) * DRAWS
        hours[arm.name] = arm.count * (seconds + per_sample[arm.n]) / 3600.0
    for entry in ENTRIES:
        seconds = fit_seconds(entry.pipeline, entry.law, entry.n, measured)
        hours[entry.name] = ENTRY_DRAWS * seconds / 3600.0
    hours["total"] = sum(hours.values())
    return hours


# ---- seeds -------------------------------------------------------------------------------------


def _prior(seed: int) -> bool:
    return any(low <= seed < high for low, high in PRIOR_SEED_RANGES)


def _seed(*labels: str | int) -> int:
    # A hash that lands in an earlier run's integer range is re-drawn with a counter, so no
    # declared sample can repeat a sketch, phase 0, review or pilot sample.
    attempt = 0
    while True:
        joined = "\x1f".join(
            str(label) for label in (*labels, *(("retry", attempt) * bool(attempt)))
        )
        digest = hashlib.blake2b(joined.encode("utf-8"), digest_size=8).digest()
        sequence = np.random.SeedSequence(entropy=SEED, spawn_key=(int.from_bytes(digest, "big"),))
        seed = int(sequence.generate_state(1)[0] % (2**31 - 1))
        if not _prior(seed):
            return seed
        attempt += 1


def sample_seed(block: str, index: int, stream: str = DECLARED) -> int:
    """The draw seed of sample ``index`` of ``block``."""
    return _seed(stream, "sample", block, index)


def fit_seed(block: str, index: int, stream: str = DECLARED) -> int:
    """The fit and tool seed of sample ``index`` of ``block``."""
    return _seed(stream, "fit", block, index)


def entry_seed(entry: Entry, draw: int, stream: str = DECLARED) -> int:
    """The draw and fit seed of draw ``draw`` of an entry simulation."""
    return _seed(stream, "entry", entry.law, entry.n, entry.pipeline, draw)


# ---- fitting and reading -----------------------------------------------------------------------

#: Pipelines whose outcome learner is a Super Learner: their user fits keep the fold learners so
#: the ensemble weights can be printed (rev A3-6, m5). Keeping them leaves the estimate unchanged.
SUPER_LEARNER_PIPELINES = frozenset({"P-ok2", "P-ok3", "P-ok4"})


def fit(law: str, pipeline: str, frame: Any, seed: int) -> Any:
    """The pipeline's ATE fit, with the options of :func:`_learner_assessment_laws.fit`."""
    from cleverly import ATE, CausalStudy, PointTreatment

    spec = PIPELINES[pipeline]
    binary = law == "L2"
    outcome, treatment = spec.learners(binary, len(frame), seed)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=laws.COVARIATES)
    options: dict[str, Any] = {"cross_fit": spec.cross_fit, "random_state": seed}
    if spec.cross_fit:
        options["n_folds"] = laws.N_FOLDS
    if not binary:
        options["q_bounds"] = laws.Q_BOUNDS
    if pipeline in SUPER_LEARNER_PIPELINES:
        options["keep_learners"] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(outcome_learner=outcome, treatment_learner=treatment, **options)
        )


def sl_weights(result: Any) -> dict[str, float] | None:
    """The outcome Super Learner's weights, averaged over the cross-fitting folds, or ``None``."""
    kept = getattr(result, "fitted_learners", None)
    if kept is None:
        return None
    folds = kept["outcome"]
    per = [folds[key].weights for key in folds]
    return {name: float(np.mean([weights[name] for weights in per])) for name in per[0]}


def reassignment_law(mode: str) -> Any:
    """The law of an arm: the shipped default, or the propensity forced to main terms (c1)."""
    from sklearn.linear_model import LogisticRegression

    from cleverly.validation import ReassignmentLaw

    if mode == "selected":
        return ReassignmentLaw()
    if mode == "main":
        return ReassignmentLaw(propensity=LogisticRegression(max_iter=2000))
    raise ValueError(f"unknown mode {mode!r}")


def _reading(item: Any) -> dict[str, Any]:
    return {
        "estimate": float(item.estimate),
        "lower": float(item.lower),
        "upper": float(item.upper),
        "band": [float(item.band[0]), float(item.band[1])],
        "carries": bool(item.carries_verdict),
        "outside": bool(item.lower > item.band[1] or item.upper < item.band[0]),
    }


def read_test(test: Any) -> dict[str, Any]:
    """One sample's row from the ``reassignment`` test: the readings as shipped and plain.

    The plain readings drop the withheld variance from the bias interval and the SE ratio's
    denominator, and count coverage against the truth without the jitter (control c2).
    """
    values = np.asarray(test.values, dtype=float)
    errors = np.asarray(test.standard_errors, dtype=float)
    plain = band_readings(list(values), list(errors), float(test.declared_effect), BANDS)
    extras = {name: float(value) for name, value in test.extras}
    return {
        "status": "ok",
        "passed": test.passed,
        "fail_only": bool(test.fail_only),
        "draws": int(values.size),
        "failed_refits": len(test.failures),
        "truth": float(test.declared_effect),
        "shipped": {item.name: _reading(item) for item in test.readings},
        "plain": {item.name: _reading(item) for item in plain},
        "extras": extras,
    }


def run_sample(arm: Arm, index: int, stream: str = DECLARED, draws: int = DRAWS) -> dict[str, Any]:
    """Draw sample ``index`` of ``arm``, fit its pipeline and read the ``reassignment`` test."""
    from cleverly.validation import refute

    start = time.process_time()
    frame = laws.draw_law(arm.law, arm.n, sample_seed(arm.block, index, stream), slope=SLOPE)
    seed = fit_seed(arm.block, index, stream)
    result = fit(arm.law, arm.pipeline, frame, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = refute(
            result,
            tests=("reassignment",),
            n_replicates=draws,
            reassignment=reassignment_law(arm.mode),
            outcome_bands=BANDS,
            random_state=seed,
        )
    row = {"arm": arm.name, "index": index, **read_test(report.tests[0])}
    row["sl_weights"] = sl_weights(result)
    row["cpu_seconds"] = time.process_time() - start
    return row


def run_entry(entry: Entry, chunk: int, stream: str = DECLARED) -> dict[str, Any]:
    """One chunk of an entry simulation: ``ENTRY_CHUNK`` draws' estimates and SEs."""
    start = time.process_time()
    psi, se = [], []
    for draw in range(chunk * ENTRY_CHUNK, (chunk + 1) * ENTRY_CHUNK):
        seed = entry_seed(entry, draw, stream)
        frame = laws.draw_law(entry.law, entry.n, seed, slope=SLOPE)
        estimate = fit(entry.law, entry.pipeline, frame, seed)["ate"]
        psi.append(float(estimate.psi))
        se.append(float(estimate.std_error))
    return {
        "entry": entry.name,
        "chunk": chunk,
        "status": "ok",
        "psi": psi,
        "se": se,
        "cpu_seconds": time.process_time() - start,
    }


def _error(identity: dict[str, Any], error: BaseException) -> dict[str, Any]:
    return {
        **identity,
        "status": "error",
        "error_type": type(error).__name__,
        "message": str(error)[:2000],
    }


def guarded_sample(arm: Arm, index: int) -> dict[str, Any]:
    """:func:`run_sample`, with an exception recorded as an error row (F8)."""
    try:
        return run_sample(arm, index)
    except Exception as error:  # every failure becomes a counted row
        return _error({"arm": arm.name, "index": index}, error)


def guarded_entry(entry: Entry, chunk: int) -> dict[str, Any]:
    """:func:`run_entry`, with an exception recorded as an error row (F8)."""
    try:
        return run_entry(entry, chunk)
    except Exception as error:  # every failure becomes a counted row
        return _error({"entry": entry.name, "chunk": chunk}, error)


# ---- rules -------------------------------------------------------------------------------------


def errored(row: Mapping[str, Any]) -> bool:
    """A task that raised: its row holds no readings."""
    return row.get("status", "ok") != "ok"


def withheld(row: Mapping[str, Any]) -> bool:
    """A sample the tool gives no verdict on: an error row, or one with a failed refit (F3)."""
    return errored(row) or int(row.get("failed_refits", 0)) > 0


def outside(row: Mapping[str, Any], name: str, *, plain: bool = False) -> bool:
    """Reading ``name`` wholly outside its band, from its interval."""
    if errored(row):
        return False
    return bool(row["plain" if plain else "shipped"][name]["outside"])


def confident_fail(row: Mapping[str, Any], *, plain: bool = False) -> bool:
    """A bias or coverage reading wholly outside its band."""
    return any(outside(row, name, plain=plain) for name in ("bias", "coverage"))


def user_fail(row: Mapping[str, Any], *, se_ratio: bool = True) -> bool:
    """What the user sees as ``passed is False`` (F2); ``se_ratio=False`` drops that reading."""
    names = READINGS if se_ratio else ("bias", "coverage")
    return any(outside(row, name) for name in names)


def right_signed(row: Mapping[str, Any]) -> bool:
    """A confident fail in P-mis's direction: bias above its band or coverage below it."""
    if errored(row):
        return False
    bias, coverage = row["shipped"]["bias"], row["shipped"]["coverage"]
    return bool(bias["lower"] > bias["band"][1] or coverage["upper"] < coverage["band"][0])


def se_ratio_below(row: Mapping[str, Any]) -> bool:
    """The SE-ratio reading wholly below its band (P-ins's direction)."""
    if errored(row):
        return False
    reading = row["shipped"]["se_ratio"]
    return bool(reading["upper"] < reading["band"][0])


def mean_interval(values: Sequence[float]) -> tuple[float, float, float]:
    """The mean and its two-sided 95% t-interval."""
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    half = float(stats.t.ppf(0.975, array.size - 1) * array.std(ddof=1) / math.sqrt(array.size))
    return mean, mean - half, mean + half


def entry_status(
    psi: Sequence[float] | np.ndarray, se: Sequence[float] | np.ndarray, truth: float
) -> dict[str, Any]:
    """An entry's readings, and whether its bias and coverage intervals lie inside the bands."""
    status = direct_status(list(psi), list(se), truth)
    inside = all(
        BANDS_FOR[name][0] <= status[name].lower and status[name].upper <= BANDS_FOR[name][1]
        for name in ("bias", "coverage")
    )
    return {
        "bias": status["bias"].estimate,
        "se_ratio": (status["se_ratio"].lower, status["se_ratio"].upper),
        "enters": bool(inside),
    }


def _cell_of(arm_name: str) -> tuple[str, int, str]:
    arm = ARMS_BY_NAME[arm_name]
    return arm.law, arm.n, arm.pipeline


def incomplete(arm_name: str, sample: Sequence[Mapping[str, Any]]) -> str | None:
    """``"incomplete: k of N"`` unless the rows' indices are exactly ``range(count)`` (F9)."""
    count = ARMS_BY_NAME[arm_name].count
    indices = sorted(int(row["index"]) for row in sample)
    if indices == list(range(count)):
        return None
    duplicates = len(indices) - len(set(indices))
    extra = f", {duplicates} duplicated" if duplicates else ""
    return f"incomplete: {len(set(indices) & set(range(count)))} of {count}{extra}"


def _pmis_bias(law: str, n: int, entries: Mapping[str, Mapping[str, Any]]) -> float | None:
    if (law, n) in PMIS_BIAS:
        return PMIS_BIAS[(law, n)]
    entry = entries.get(Entry(law, n, "P-mis").name)
    if entry is None or entry.get("bias") is None:
        return None
    return float(entry["bias"])


def se_ratio_counted(arm_name: str, entries: Mapping[str, Mapping[str, Any]]) -> bool:
    """Whether the arm's SE-ratio fails are false alarms: its true SE ratio is inside the band.

    Unknown counts as inside, the conservative choice.
    """
    law, n, pipeline = _cell_of(arm_name)
    entry = entries.get(Entry(law, n, pipeline).name)
    if entry is not None and entry.get("se_ratio") is not None:
        lower, upper = entry["se_ratio"]
    elif (pipeline, law, n) in RECORDED_ENTRIES:
        _, lower, upper = RECORDED_ENTRIES[(pipeline, law, n)]
    else:
        return True
    return bool(BANDS.se_ratio[0] < lower and upper < BANDS.se_ratio[1])


def _keep_bias(row: Mapping[str, Any]) -> float:
    # An error row has no reading; it enters the keep mean at zero, against the claim.
    return 0.0 if errored(row) else float(row["shipped"]["bias"]["estimate"])


def verdicts(
    rows: Mapping[str, Sequence[Mapping[str, Any]]], entries: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Each rule's outcome from the arms' rows and the entries' statuses.

    ``rows`` maps an arm's name to its sample rows; ``entries`` maps an entry's name to
    :func:`entry_status`. Every cap and minimum comes from the arm's declared count. An arm that
    is incomplete, or whose witness did not enter, gives its rule ``passed=None`` and the reason.
    """
    out: dict[str, dict[str, Any]] = {}
    for rule in RULES:
        arm = rule.arms[0]
        law, n, pipeline = _cell_of(arm)
        count = ARMS_BY_NAME[arm].count
        sample = list(rows.get(arm, ()))
        entry = entries.get(Entry(law, n, pipeline).name)
        if rule.kind == "false_alarm" and entry is not None and not entry["enters"]:
            out[rule.name] = {"passed": None, "reason": f"{pipeline} did not enter at n = {n}"}
            continue
        if not sample:
            out[rule.name] = {"passed": None, "reason": "not run"}
            continue
        reason = incomplete(arm, sample)
        if reason is not None:
            out[rule.name] = {"passed": None, "reason": reason}
            continue
        held = sum(withheld(row) for row in sample)
        errors = sum(errored(row) for row in sample)
        shown: dict[str, Any] = {"of": count, "withheld": held, "errors": errors}
        if rule.kind in ("detect", "c1"):
            # A withheld sample is a miss for detection and a hit for c1: against the claim.
            hits = sum(
                (right_signed(row) and not withheld(row))
                if rule.kind == "detect"
                else (right_signed(row) or withheld(row))
                for row in sample
            )
            minimum = detect_minimum(count)
            reference = _pmis_bias(law, n, entries)
            means = mean_interval([_keep_bias(row) for row in sample])
            detect = hits >= minimum
            keep = reference is not None and means[1] >= reference / 3.0
            shown |= {"hits": hits, "minimum": minimum, "cp": clopper_pearson_bounds(hits, count)}
            shown |= {"mean_bias": means, "reference": reference}
            shown["passed"] = detect if rule.kind == "detect" else not detect and not keep
        elif rule.kind == "keep":
            reference = _pmis_bias(law, n, entries)
            means = mean_interval([_keep_bias(row) for row in sample])
            shown |= {"mean_bias": means, "reference": reference}
            shown["passed"] = None if reference is None else bool(means[1] >= reference / 3.0)
            if reference is None:
                shown["reason"] = f"no P-mis reference at {law} n = {n}"
        elif rule.kind == "false_alarm":
            counted = se_ratio_counted(arm, entries)
            fails = sum(user_fail(row, se_ratio=counted) or withheld(row) for row in sample)
            cap = false_alarm_cap(count)
            shown |= {
                "fails": fails,
                "cap": cap,
                "se_ratio_counted": counted,
                "cp": clopper_pearson_bounds(fails, count),
                "passed": fails <= cap,
            }
        elif rule.kind == "c2":
            fails = sum(confident_fail(row, plain=True) for row in sample)
            cap = false_alarm_cap(count)
            shown |= {"plain_fails": fails, "cap": cap, "passed": fails > cap}
        elif rule.kind == "se_ratio":
            below = sum(se_ratio_below(row) and not withheld(row) for row in sample)
            minimum = detect_minimum(count)
            shown |= {"below": below, "minimum": minimum, "passed": below >= minimum}
        out[rule.name] = shown
    return out


def claims(shown: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """The line naming the witnesses each type's size claim rests on, as the pilot's B2 did."""
    out: dict[str, str] = {}
    for family, word in (("gaussian", "continuous"), ("binomial", "binary")):
        rests, missing, failed = [], [], []
        for rule in FALSE_ALARM_RULES:
            if rule.family != family:
                continue
            verdict = shown.get(rule.name, {})
            if verdict.get("passed") is True:
                rests.append(rule.arms[0])
            elif verdict.get("passed") is False:
                failed.append(rule.arms[0])
            else:
                missing.append(f"{rule.arms[0]} ({verdict.get('reason', 'not run')})")
        if failed:
            line = f"no {word} size claim: {', '.join(failed)} exceeded its cap"
        elif not rests:
            line = f"no {word} size claim: no false-alarm gate passed"
        else:
            line = f"the {word} size claim rests on {', '.join(rests)}"
        if missing:
            line += f"; withheld: {', '.join(missing)}"
        out[word] = line
    return out


def printed(
    rows: Mapping[str, Sequence[Mapping[str, Any]]], entries: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Every number plan section 8 prints and the docs may quote, with no rule (F10)."""
    out: dict[str, Any] = {"omissions": dict(OMISSIONS)}
    counts: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        sample = list(rows.get(arm.name, ()))
        if not sample:
            continue
        counted = se_ratio_counted(arm.name, entries)
        counts[arm.name] = {
            "rows": len(sample),
            "passed_false_as_shipped": sum(row.get("passed") is False for row in sample),
            "user_fails": sum(user_fail(row, se_ratio=counted) for row in sample),
            "bias_or_coverage_fails": sum(confident_fail(row) for row in sample),
            "se_ratio_fails": sum(outside(row, "se_ratio") for row in sample),
            "plain_fails": sum(confident_fail(row, plain=True) for row in sample),
            "withheld": sum(withheld(row) for row in sample),
            "errors": sum(errored(row) for row in sample),
            "failed_refits": sum(int(row.get("failed_refits", 0)) for row in sample),
            "carrying_samples": sum(
                not errored(row) and all(r["carries"] for r in row["shipped"].values())
                for row in sample
            ),
        }
    out["counts"] = counts

    # P-mis: detection share and mean-reading fraction in every cell, L2 by size.
    detection: dict[str, Any] = {}
    for arm in ARMS:
        if arm.pipeline != "P-mis" or arm.mode != "selected" or arm.name not in rows:
            continue
        sample = [row for row in rows[arm.name] if not errored(row)]
        if len(sample) < 2:
            continue
        hits = sum(right_signed(row) and not withheld(row) for row in rows[arm.name])
        reference = _pmis_bias(arm.law, arm.n, entries)
        bias = [row["shipped"]["bias"]["estimate"] for row in sample]
        detection[arm.name] = {
            "n": arm.n,
            "hits": hits,
            "of": len(rows[arm.name]),
            "cp": clopper_pearson_bounds(hits, len(rows[arm.name])),
            "mean_bias": mean_interval(bias),
            "reference": reference,
            "mean_fraction": None
            if reference is None
            else mean_interval([value / reference for value in bias]),
        }
    out["detection"] = detection

    # The reference-effect correlation on L2, for P-mis and P-qg at each size.
    correlation: dict[str, float | None] = {}
    for arm in ARMS:
        if arm.law != "L2" or arm.mode != "selected" or arm.pipeline not in ("P-mis", "P-qg"):
            continue
        sample = [row for row in rows.get(arm.name, ()) if not errored(row)]
        if len(sample) < 3:
            continue
        effects = [
            row["extras"]["reference mean, arm 1"] - row["extras"]["reference mean, arm 0"]
            for row in sample
        ]
        bias = [row["shipped"]["bias"]["estimate"] for row in sample]
        if np.std(effects) == 0.0 or np.std(bias) == 0.0:
            correlation[arm.name] = None  # undefined: one side does not vary
            continue
        correlation[arm.name] = float(np.corrcoef(effects, bias)[0, 1])
    out["reference_correlation"] = correlation

    # P-qg's drift with n on L2: its mean bias reading at each size, and 4000 less 1000.
    drift: dict[str, Any] = {}
    means: dict[int, tuple[float, float]] = {}
    for n in (1_000, 2_000, 4_000):
        sample = [row for row in rows.get(f"L2-{n}-P-qg", ()) if not errored(row)]
        if len(sample) < 2:
            continue
        values = np.asarray([row["shipped"]["bias"]["estimate"] for row in sample], dtype=float)
        drift[f"n{n}"] = mean_interval(values.tolist())
        means[n] = (float(values.mean()), float(values.var(ddof=1) / values.size))
    if 1_000 in means and 4_000 in means:
        difference = means[4_000][0] - means[1_000][0]
        half = 1.959963984540054 * math.sqrt(means[4_000][1] + means[1_000][1])
        drift["difference"] = (difference, difference - half, difference + half)
    out["pqg_drift_L2"] = drift

    # Fidelity: each false-alarm arm's mean bias reading against its entry's bias.
    fidelity: dict[str, Any] = {}
    for rule in FALSE_ALARM_RULES:
        name = rule.arms[0]
        law, n, pipeline = _cell_of(name)
        sample = [row for row in rows.get(name, ()) if not errored(row)]
        if len(sample) < 2:
            continue
        entry = entries.get(Entry(law, n, pipeline).name)
        if entry is not None:
            truth = entry.get("bias")
        else:
            truth = RECORDED_ENTRIES.get((pipeline, law, n), (None, None, None))[0]
        fidelity[name] = {
            "mean_bias": mean_interval([row["shipped"]["bias"]["estimate"] for row in sample]),
            "entry_bias": truth,
        }
    out["fidelity"] = fidelity

    # Each Super Learner witness's mean ensemble weights over its user fits.
    weights: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        recorded = [row["sl_weights"] for row in rows.get(arm.name, ()) if row.get("sl_weights")]
        if recorded:
            weights[arm.name] = {
                name: float(np.mean([item[name] for item in recorded])) for name in recorded[0]
            }
    out["sl_weights"] = weights

    # The SE-ratio fails of every arm whose SE ratio is a false alarm, beside S6.
    out["se_ratio"] = {
        name: {"fails": shown["se_ratio_fails"], "counted": se_ratio_counted(name, entries)}
        for name, shown in counts.items()
        if ARMS_BY_NAME[name].pipeline not in ("P-mis", "P-ins")
    }
    return out


# ---- the runner --------------------------------------------------------------------------------

MANIFEST = "manifest.json"
#: The study code a run depends on, hashed into its manifest beside the library's own tree.
STUDY_MODULES: tuple[str, ...] = (
    "tests/studies/learner_assessment_reassignment.py",
    "tests/studies/_learner_assessment_laws.py",
    "tests/studies/_learner_assessment_rules.py",
)
PACKAGES = ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl")


def _pin_threads() -> None:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*arguments: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip()


def provenance() -> dict[str, Any]:
    """What a run's results depend on: commit, versions and hashes (F12)."""
    library = hashlib.sha256()
    for path in sorted((ROOT / "src" / "cleverly").rglob("*.py")):
        library.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        library.update(path.read_bytes())
    versions = {"python": platform.python_version()}
    for package in (*PACKAGES, "cleverly"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "absent"
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": _git("status", "--porcelain", "--", "src", "tests/studies") != "",
        "versions": versions,
        "library_sha256": library.hexdigest(),
        "module_sha256": {name: _sha256(ROOT / name) for name in STUDY_MODULES},
    }


def write_manifest(
    out: Path, jobs: int, argv: Sequence[str], shard: tuple[int, int] = (0, 1)
) -> dict[str, Any]:
    """Write or extend ``out/manifest.json``; stop if a resume's provenance or shard differs."""
    record = provenance()
    spec = f"{shard[0]}/{shard[1]}"
    session = {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": list(argv),
        "jobs": jobs,
        "cpus": os.cpu_count(),
    }
    path = out / MANIFEST
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["provenance"] != record:
            changed = sorted(
                key for key in record if manifest["provenance"].get(key) != record[key]
            )
            raise SystemExit(
                f"{path} records a different provenance ({', '.join(changed)}); resume only "
                "under the code and versions that started the run, or start a fresh directory"
            )
        if manifest.get("shard", "0/1") != spec:
            raise SystemExit(
                f"{path} holds shard {manifest.get('shard', '0/1')}, not {spec}; give each shard "
                "its own directory"
            )
        manifest["sessions"].append(session)
    else:
        manifest = {"study": "learner-assessment-reassignment", "provenance": record}
        manifest["shard"] = spec
        manifest["sessions"] = [session]
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def _repair(path: Path) -> None:
    """Drop a last line a kill cut short, so appended rows start on their own line (F8)."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def _read(path: Path) -> list[dict[str, Any]]:
    """The rows of a JSONL file, skipping a cut last line; a bad earlier line still raises."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    for position, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if position == len(lines) - 1:
                break
            raise
    return rows


def _done(path: Path, key: str) -> set[int]:
    return {int(row[key]) for row in _read(path)}


def _append(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _run_tasks(
    tasks: Iterable[tuple[Callable[..., dict[str, Any]], tuple[Any, ...], Path]], jobs: int
) -> None:
    with ProcessPoolExecutor(max_workers=jobs, initializer=_pin_threads) as pool:
        futures = {pool.submit(function, *args): out for function, args, out in tasks}
        for future in as_completed(futures):
            _append(futures[future], future.result())


def entry_statuses(out: Path) -> dict[str, dict[str, Any]]:
    """Each completed entry's :func:`entry_status`, from its chunks under ``out``.

    An entry with an error chunk does not enter, and has no bias or SE ratio.
    """
    statuses = {}
    for entry in ENTRIES:
        chunks = _read(out / f"{entry.name}.jsonl")
        if {int(chunk["chunk"]) for chunk in chunks} != set(range(ENTRY_DRAWS // ENTRY_CHUNK)):
            continue
        failed = [chunk for chunk in chunks if chunk.get("status", "ok") != "ok"]
        if failed:
            statuses[entry.name] = {
                "bias": None,
                "se_ratio": None,
                "enters": False,
                "error": f"{len(failed)} chunk(s) raised {failed[0]['error_type']}",
            }
            continue
        psi = [x for chunk in chunks for x in chunk["psi"]]
        se = [x for chunk in chunks for x in chunk["se"]]
        truth = float(laws.truth(entry.law, slope=SLOPE))
        statuses[entry.name] = entry_status(psi, se, truth)
    return statuses


def summarize(out: Path) -> dict[str, Any]:
    """The verdicts, claims, consequences and printed numbers of the rows under ``out``."""
    statuses = entry_statuses(out)
    rows = {arm.name: _read(out / f"{arm.name}.jsonl") for arm in ARMS}
    shown = verdicts(rows, statuses)
    return {
        "entries": statuses,
        "rules": shown,
        "claims": claims(shown),
        "consequences": {
            name: CONSEQUENCES[name]
            for name, verdict in shown.items()
            if verdict["passed"] is False
        },
        "family_wise": {
            "rate": FALSE_ALARM_RATE,
            "level": FAMILY_LEVEL,
            "probability": family_wise_pass(FALSE_ALARM_RATE),
        },
        "printed": printed(rows, statuses),
    }


#: A unit of work: ``("entry", entry name, chunk)`` or ``("sample", arm name, index)``.
Task = tuple[str, str, int]


def _gate_entry(arm: Arm) -> Entry | None:
    """The entry whose result decides whether ``arm`` runs: a witness's or P-qg's own."""
    entry = Entry(arm.law, arm.n, arm.pipeline)
    if arm.pipeline == "P-mis" or entry not in ENTRIES:
        return None
    return entry


def task_seconds(task: Task) -> float:
    """The declared CPU seconds of one task."""
    kind, name, _ = task
    if kind == "entry":
        entry = next(item for item in ENTRIES if item.name == name)
        return ENTRY_CHUNK * fit_seconds(entry.pipeline, entry.law, entry.n)
    arm = ARMS_BY_NAME[name]
    return DRAWS * fit_seconds(arm.pipeline, arm.law, arm.n) + SAMPLE_OVERHEAD_SECONDS[arm.n]


def all_tasks() -> list[Task]:
    """Every task of the run: each entry chunk and each arm sample."""
    tasks: list[Task] = [
        ("entry", entry.name, chunk)
        for entry in ENTRIES
        for chunk in range(ENTRY_DRAWS // ENTRY_CHUNK)
    ]
    tasks += [("sample", arm.name, index) for arm in ARMS for index in range(arm.count)]
    return tasks


def shard_plan(shards: int) -> list[list[Task]]:
    """Split the run into ``shards`` parts of about equal declared seconds, deterministically.

    An arm whose running depends on an entry travels with that entry's chunks as one unit, so
    each shard decides its own arms from entries it ran itself and no shard waits on another.
    Every other sample, and P-mis's entries (which only set a reference), is its own unit. The
    units are placed largest first on the least-loaded shard (ties to the lowest shard).
    """
    if shards < 1:
        raise ValueError("shards must be at least 1")
    grouped: dict[str, list[Task]] = {}
    units: list[list[Task]] = []
    gate_of = {arm.name: _gate_entry(arm) for arm in ARMS}
    gating = {entry.name for entry in gate_of.values() if entry is not None}
    for task in all_tasks():
        kind, name, _ = task
        key: str | None
        if kind == "entry":
            key = name if name in gating else None
        else:
            entry = gate_of[name]
            key = None if entry is None else entry.name
        if key is None:
            units.append([task])
        else:
            grouped.setdefault(key, []).append(task)
    units += list(grouped.values())
    units.sort(key=lambda unit: (-sum(task_seconds(task) for task in unit), unit[0]))
    plan: list[list[Task]] = [[] for _ in range(shards)]
    load = [0.0] * shards
    for unit in units:
        target = min(range(shards), key=lambda k: (load[k], k))
        plan[target].extend(unit)
        load[target] += sum(task_seconds(task) for task in unit)
    return [sorted(part) for part in plan]


def shard_hours(shards: int) -> list[float]:
    """Each shard's declared CPU-hours."""
    return [sum(task_seconds(task) for task in part) / 3600.0 for part in shard_plan(shards)]


def _parse_shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    shard = (int(index), int(count))
    if not 0 <= shard[0] < shard[1]:
        raise argparse.ArgumentTypeError(f"--shard must be K/N with 0 <= K < N; got {text!r}")
    return shard


def run(out: Path, jobs: int, argv: Sequence[str] = (), shard: tuple[int, int] = (0, 1)) -> None:
    """Run this shard's entries, then its arms whose witness entered; resumable and crash-safe.

    With one shard, also write ``verdicts.json``; with several, :func:`combine` does.
    """
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out, jobs, argv, shard)
    mine = shard_plan(shard[1])[shard[0]]
    entries = {entry.name: entry for entry in ENTRIES}
    tasks: list[tuple[Callable[..., dict[str, Any]], tuple[Any, ...], Path]] = []
    for name in sorted({name for kind, name, _ in mine if kind == "entry"}):
        path = out / f"{name}.jsonl"
        _repair(path)
        done = _done(path, "chunk")
        tasks += [
            (guarded_entry, (entries[name], chunk), path)
            for kind, task_name, chunk in mine
            if kind == "entry" and task_name == name and chunk not in done
        ]
    _run_tasks(tasks, jobs)
    statuses = entry_statuses(out)
    tasks = []
    names = sorted({name for kind, name, _ in mine if kind == "sample"})
    for arm in sorted(
        (ARMS_BY_NAME[name] for name in names), key=lambda a: -task_seconds(("sample", a.name, 0))
    ):
        gate = _gate_entry(arm)
        if gate is not None:
            if gate.name not in statuses:
                raise RuntimeError(f"{arm.name} needs {gate.name}, which this shard did not finish")
            if not statuses[gate.name]["enters"]:
                continue
        path = out / f"{arm.name}.jsonl"
        _repair(path)
        done = _done(path, "index")
        tasks += [
            (guarded_sample, (arm, index), path)
            for kind, name, index in mine
            if kind == "sample" and name == arm.name and index not in done
        ]
    _run_tasks(tasks, jobs)
    if shard[1] == 1:
        (out / "verdicts.json").write_text(json.dumps(summarize(out), indent=1) + "\n")


def combine(out: Path, shard_dirs: Sequence[Path]) -> dict[str, Any]:
    """Merge the shards' rows into ``out``, write its manifest and ``verdicts.json``.

    Every shard must record the same provenance, the shards must be ``0`` to ``N - 1`` of one
    ``N`` exactly once, and no sample or entry chunk may come from two shards.
    """
    manifests = [json.loads((path / MANIFEST).read_text(encoding="utf-8")) for path in shard_dirs]
    specs = [manifest.get("shard", "0/1") for manifest in manifests]
    counts = {int(spec.split("/")[1]) for spec in specs}
    if len(counts) != 1 or sorted(int(spec.split("/")[0]) for spec in specs) != list(
        range(counts.pop())
    ):
        raise SystemExit(f"the shards {specs} are not 0 to N-1 of one N, each once")
    if any(manifest["provenance"] != manifests[0]["provenance"] for manifest in manifests):
        raise SystemExit("the shards record different provenance; combine only one run's shards")
    out.mkdir(parents=True, exist_ok=True)
    merged: dict[str, list[dict[str, Any]]] = {}
    owner: dict[tuple[str, int], Path] = {}
    for path in shard_dirs:
        for file in sorted(path.glob("*.jsonl")):
            for row in _read(file):
                key = (file.name, int(row["index"] if "index" in row else row["chunk"]))
                if key in owner:
                    raise SystemExit(
                        f"{file.name} row {key[1]} comes from both {owner[key]} and {path}"
                    )
                owner[key] = path
                merged.setdefault(file.name, []).append(row)
    for name, rows in merged.items():
        rows.sort(key=lambda row: int(row["index"] if "index" in row else row["chunk"]))
        (out / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    combined = {
        "study": "learner-assessment-reassignment",
        "provenance": manifests[0]["provenance"],
        "shards": [
            {"shard": spec, "directory": str(path), "sessions": manifest["sessions"]}
            for spec, path, manifest in zip(specs, shard_dirs, manifests, strict=True)
        ],
    }
    (out / MANIFEST).write_text(json.dumps(combined, indent=1) + "\n", encoding="utf-8")
    summary = summarize(out)
    (out / "verdicts.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def smoke(draws: int = 10) -> dict[str, Any]:
    """One sample per pipeline at each declared size, from the smoke stream, at ``draws``.

    Returns each run's row, the measured seconds of one fit, ``(pipeline, law, n) -> s`` (the
    faster of two fits of the smoke sample), and each size's per-sample overhead: the row's
    CPU time less its ``draws + 1`` fits, which leaves the selection and the reference AIPW.
    """
    measured: dict[tuple[str, str, int], float] = {}
    overhead: dict[int, list[float]] = {}
    rows = {}
    for arm in ARMS:
        key = (arm.pipeline, arm.law, arm.n)
        if key in measured or arm.mode != "selected":
            continue
        frame = laws.draw_law(arm.law, arm.n, sample_seed(arm.block, 0, SMOKE), slope=SLOPE)
        seed = fit_seed(arm.block, 0, SMOKE)
        times = []
        for _ in range(2):
            start = time.process_time()
            fit(arm.law, arm.pipeline, frame, seed)
            times.append(time.process_time() - start)
        measured[key] = min(times)
        row = run_sample(arm, 0, stream=SMOKE, draws=draws)
        rows[arm.name] = row
        overhead.setdefault(arm.n, []).append(row["cpu_seconds"] - (draws + 1) * measured[key])
    per_sample = {n: max(0.0, float(np.median(values))) for n, values in overhead.items()}
    return {"rows": rows, "measured": measured, "overhead": per_sample}


def main(argv: Sequence[str] | None = None) -> None:
    """Command line: ``run --out DIR --jobs N [--shard K/N]``, ``combine --out DIR SHARD...``,
    ``plan [--shards N]`` or ``smoke [--draws R]``."""
    parser = argparse.ArgumentParser(prog="learner_assessment_reassignment")
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    runner.add_argument("--shard", type=_parse_shard, default=(0, 1), help="K/N, from 0/1")
    joiner = commands.add_parser("combine")
    joiner.add_argument("--out", type=Path, required=True)
    joiner.add_argument("shards", type=Path, nargs="+")
    planner = commands.add_parser("plan")
    planner.add_argument("--shards", type=int, default=3)
    smoker = commands.add_parser("smoke")
    smoker.add_argument("--draws", type=int, default=10)
    arguments = parser.parse_args(argv)
    _pin_threads()
    if arguments.command == "run":
        command = list(sys.argv if argv is None else argv)
        run(arguments.out, arguments.jobs, command, arguments.shard)
        return
    if arguments.command == "combine":
        summary = combine(arguments.out, arguments.shards)
        for line in summary["claims"].values():
            print(line)
        return
    if arguments.command == "plan":
        for index, hours in enumerate(shard_hours(arguments.shards)):
            print(f"shard {index}/{arguments.shards}: {hours:.1f} CPU-h at the declared seconds")
        return
    result = smoke(arguments.draws)
    for name, row in result["rows"].items():
        shown = {k: round(v["estimate"], 3) for k, v in row["shipped"].items()}
        print(name, f"{row['cpu_seconds']:.1f}s", shown, "passed", row["passed"])
    for key, seconds in result["measured"].items():
        print("per fit", key, f"{seconds:.3f}s")
    for n, seconds in result["overhead"].items():
        print("per-sample overhead", n, f"{seconds:.1f}s")
    print("family-wise pass at the declared rate:", round(family_wise_pass(FALSE_ALARM_RATE), 3))
    print("budget at declared seconds (CPU-h):", round(budget()["total"], 1))
    at_measured = budget(result["measured"], result["overhead"])
    print("budget at measured seconds (CPU-h):", round(at_measured["total"], 1))


if __name__ == "__main__":
    main()
