"""Declared design of the X130 Part A3 study of the ``reassignment`` check (not yet registered).

The subject is the fail-only verdict of :func:`cleverly.validation.refute`'s ``reassignment`` test (and of
``result.diagnostics.learners()``'s check of that name): on each sample it reads bias, SE ratio and
coverage against the exact truth of a law built from the sample, and reports a confident fail or
nothing. The study checks, on known laws, that the verdict fails a pipeline known to be wrong and
rarely fails a valid one (X130 plan A3, rev A3-6, sections 6 and 8, plans repository). It follows
the pilot, which passed every gate for both outcome types, and re-reads the same pipelines at the
sizes and sample counts section 8 declares.

**The laws.** L1 (continuous) and L2 (binary, ``c1 = 0.5``), from
:mod:`tests.studies._learner_assessment_laws`, unchanged.

**The pipelines.** P-mis, P-ins and P-ok are the declared ones. P-qg is P-par's outcome learner on
L1's basis with P-mis's main-terms propensity. P-ok2 is P-ok's outcome Super Learner with a depth-2
booster propensity (continuous witness). P-ok3 adds P-qg's outcome learner to P-ok2's Super Learner
(binary witness, class-holding); P-ok4 is P-ok's outcome Super Learner with an early-stopping
booster propensity (binary witness, flexible on both sides).

**Cells.** Each arm reads one sample per index from its own seed block, the tool as shipped
(``ReassignmentLaw()`` defaults, ``R = 400``):

- R1, continuous verdicts, L1 at ``n = 1000`` and ``4000``: P-mis (G1, G4), P-qg (G3, c2) and
  P-ok2 (G2), with the false-alarm caps recomputed from the binomial for each count.
- R2, binary verdicts, L2 at ``n = 4000``: P-mis (B1, B4), P-ok3 and P-ok4 (B2), P-qg (B3). L2 at
  ``n = 1000`` gates P-qg (B5); P-mis there, and both at ``n = 2000``, are printed.
- R3, the SE-ratio verdict: P-ins on L1 at ``n = 1000`` (S6), with the witnesses' and P-qg's
  SE-ratio counts.
- R4, controls: (c1) P-mis read with the generated propensity forced to cross-fitted main terms,
  on every gated cell, must fail its detection rules; (c2) P-qg's R1 fits read without the
  withheld variance must exceed the false-alarm cap.

**Entry.** Before any arm at L1 ``n = 4000``, direct simulations (``R = 2000``) of P-ok2, P-qg and
P-mis there. A witness enters when its bias and coverage intervals lie inside the bands; one that
does not enter has its arm withheld and its claim narrowed (Q7). P-mis's entry gives G4's
reference at that size. The other cells' entries are the pilot's (:data:`RECORDED_ENTRIES`).

**Red reading.** A red rule is a defect suspect until diagnosed. No threshold, count, law,
pipeline or seed moves after a verdict is seen; a fix re-runs under a fresh declaration.

Run (after the design review)::

    OMP_NUM_THREADS=1 PYTHONPATH=. python -m tests.studies.learner_assessment_reassignment \\
        run --out <dir> --jobs <cores>

``smoke`` fits one tiny sample per pipeline from the smoke stream and prints the measured
seconds per fit and the budget they imply; it never touches a declared seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from cleverly.validation._readings import EquivalenceBands, band_readings
from tests.studies import _learner_assessment_laws as laws
from tests.studies._learner_assessment_rules import clopper_pearson_bounds, direct_status

#: The study's seed root. Every declared sample, entry draw and refit seed derives from it.
SEED = 20271306
#: L2's slope ``c1``, as phase 0 chose.
SLOPE = 0.5
#: Draws per reassignment sample (the tool's calibrated minimum), and per entry simulation.
DRAWS = 400
ENTRY_DRAWS = 2_000
ENTRY_CHUNK = 100
#: The false-alarm rate at which each cap passes with at least :data:`CAP_LEVEL`.
CAP_RATE = 0.03
CAP_LEVEL = 0.9
#: Detection: at least this many right-signed confident fails of P-mis's 30.
DETECT_MIN: Mapping[int, int] = {30: 21}
#: S6: at least this many of P-ins's 30 SE-ratio readings wholly below the band.
S6_MIN = 21
BANDS = EquivalenceBands()

#: Each band as an interval, for the entry rule.
BANDS_FOR: Mapping[str, tuple[float, float]] = {
    "bias": (-BANDS.bias, BANDS.bias),
    "se_ratio": (BANDS.se_ratio[0], BANDS.se_ratio[1]),
    "coverage": (BANDS.coverage[0], BANDS.coverage[1]),
}

DECLARED = "declared"
SMOKE = "smoke"
STREAMS = (DECLARED, SMOKE)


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


ARMS: tuple[Arm, ...] = (
    # R1, continuous verdicts
    _arm("L1", 1_000, "P-mis", 30),
    _arm("L1", 1_000, "P-qg", 60),
    _arm("L1", 1_000, "P-ok2", 80),
    _arm("L1", 4_000, "P-mis", 30),
    _arm("L1", 4_000, "P-qg", 60),
    _arm("L1", 4_000, "P-ok2", 40),
    # R2, binary verdicts at the gated size, and the printed sizes
    _arm("L2", 4_000, "P-mis", 30),
    _arm("L2", 4_000, "P-qg", 60),
    _arm("L2", 4_000, "P-ok3", 80),
    _arm("L2", 4_000, "P-ok4", 80),
    _arm("L2", 1_000, "P-mis", 30),
    _arm("L2", 1_000, "P-qg", 30),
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


#: Entries this study runs first (Q7): the L1 ``n = 4000`` witness and false-alarm pipeline, and
#: P-mis's true bias there for G4.
ENTRIES: tuple[Entry, ...] = (
    Entry("L1", 4_000, "P-ok2"),
    Entry("L1", 4_000, "P-qg"),
    Entry("L1", 4_000, "P-mis"),
)

#: The pilot's recorded entries (``R = 2000``): ``(pipeline, law, n) -> (bias, SE-ratio lower,
#: SE-ratio upper)``, bias in SD units. Each entered; the SE-ratio interval decides whether the
#: pipeline's SE-ratio count enters S6. P-mis's biases are phase 0's.
RECORDED_ENTRIES: Mapping[tuple[str, str, int], tuple[float, float, float]] = {
    ("P-ok2", "L1", 1_000): (0.116, 0.941, 1.002),
    ("P-qg", "L1", 1_000): (-0.046, 0.907, 0.967),
    ("P-ok3", "L2", 4_000): (0.053, 0.885, 0.942),
    ("P-ok4", "L2", 4_000): (0.115, 0.946, 1.008),
    ("P-qg", "L2", 4_000): (0.022, 0.907, 0.964),
    ("P-qg", "L2", 1_000): (-0.002, 0.896, 0.954),
}
#: P-mis's true bias (SD) where it is known before the run (phase 0).
PMIS_BIAS: Mapping[tuple[str, int], float] = {("L1", 1_000): 1.62, ("L2", 4_000): 1.19}


def false_alarm_cap(count: int, rate: float = CAP_RATE, level: float = CAP_LEVEL) -> int:
    """The smallest cap ``c`` at which ``P(Binomial(count, rate) <= c) >= level``."""
    cap = 0
    while stats.binom.cdf(cap, count, rate) < level:
        cap += 1
    return cap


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
        The arms it reads.
    """

    name: str
    kind: str
    arms: tuple[str, ...]


def _rules() -> tuple[Rule, ...]:
    rules: list[Rule] = []
    for n in (1_000, 4_000):
        cell = f"L1-{n}"
        rules += [
            Rule(f"G1 {cell}", "detect", (f"{cell}-P-mis",)),
            Rule(f"G2 {cell}", "false_alarm", (f"{cell}-P-ok2",)),
            Rule(f"G3 {cell}", "false_alarm", (f"{cell}-P-qg",)),
            Rule(f"G4 {cell}", "keep", (f"{cell}-P-mis",)),
            Rule(f"c1 {cell}", "c1", (f"{cell}-P-mis-main",)),
            Rule(f"c2 {cell}", "c2", (f"{cell}-P-qg",)),
        ]
    rules += [
        Rule("B1 L2-4000", "detect", ("L2-4000-P-mis",)),
        Rule("B2 L2-4000 P-ok3", "false_alarm", ("L2-4000-P-ok3",)),
        Rule("B2 L2-4000 P-ok4", "false_alarm", ("L2-4000-P-ok4",)),
        Rule("B3 L2-4000", "false_alarm", ("L2-4000-P-qg",)),
        Rule("B4 L2-4000", "keep", ("L2-4000-P-mis",)),
        Rule("B5 L2-1000", "false_alarm", ("L2-1000-P-qg",)),
        Rule("c1 L2-4000", "c1", ("L2-4000-P-mis-main",)),
        Rule(
            "S6",
            "se_ratio",
            (
                "L1-1000-P-ins",
                "L1-1000-P-ok2",
                "L1-4000-P-ok2",
                "L1-1000-P-qg",
                "L1-4000-P-qg",
                "L2-4000-P-ok3",
                "L2-4000-P-ok4",
                "L2-4000-P-qg",
            ),
        ),
    ]
    return tuple(rules)


RULES: tuple[Rule, ...] = _rules()

#: Measured seconds per fit (plan A3 section 6's CPU estimate and cell B's restart), with P-ok2
#: on L1 at ``n = 4000`` assumed at 3 s, as section 8 states. The smoke re-measures them.
FIT_SECONDS: Mapping[tuple[str, str, int], float] = {
    ("P-ok2", "L1", 1_000): 1.9,
    ("P-ok2", "L1", 4_000): 3.0,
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


def _seed(*labels: str | int) -> int:
    joined = "\x1f".join(str(label) for label in labels)
    digest = hashlib.blake2b(joined.encode("utf-8"), digest_size=8).digest()
    sequence = np.random.SeedSequence(entropy=SEED, spawn_key=(int.from_bytes(digest, "big"),))
    return int(sequence.generate_state(1)[0] % (2**31 - 1))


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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(outcome_learner=outcome, treatment_learner=treatment, **options)
        )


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
    bands = BANDS if draws >= BANDS.minimum_draws else replace(BANDS, minimum_draws=draws)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = refute(
            result,
            tests=("reassignment",),
            n_replicates=draws,
            reassignment=reassignment_law(arm.mode),
            outcome_bands=bands,
            random_state=seed,
        )
    row = {"arm": arm.name, "index": index, **read_test(report.tests[0])}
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
        "psi": psi,
        "se": se,
        "cpu_seconds": time.process_time() - start,
    }


# ---- rules -------------------------------------------------------------------------------------


def confident_fail(row: Mapping[str, Any], *, plain: bool = False) -> bool:
    """A bias or coverage reading wholly outside its band; as shipped, only where it carries."""
    readings = row["plain" if plain else "shipped"]
    return any(
        readings[name]["outside"] and (plain or readings[name]["carries"])
        for name in ("bias", "coverage")
    )


def right_signed(row: Mapping[str, Any]) -> bool:
    """A confident fail in P-mis's direction: bias above its band or coverage below it."""
    shipped = row["shipped"]
    bias, coverage = shipped["bias"], shipped["coverage"]
    return bool(
        (bias["carries"] and bias["lower"] > bias["band"][1])
        or (coverage["carries"] and coverage["upper"] < coverage["band"][0])
    )


def se_ratio_fail(row: Mapping[str, Any]) -> bool:
    """The SE-ratio reading as shipped, wholly outside its band."""
    reading = row["shipped"]["se_ratio"]
    return bool(reading["carries"] and reading["outside"])


def se_ratio_below(row: Mapping[str, Any]) -> bool:
    """The SE-ratio reading as shipped, wholly below its band (P-ins's direction)."""
    reading = row["shipped"]["se_ratio"]
    return bool(reading["carries"] and reading["upper"] < reading["band"][0])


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


def verdicts(
    rows: Mapping[str, Sequence[Mapping[str, Any]]], entries: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Each rule's outcome from the arms' rows and the entries' statuses.

    ``rows`` maps an arm's name to its sample rows; ``entries`` maps an entry's name to
    :func:`entry_status`. An arm whose witness did not enter, or with no rows, gives its rule
    ``passed=None`` and the reason.
    """
    out: dict[str, dict[str, Any]] = {}
    for rule in RULES:
        arm = rule.arms[0]
        law, n, pipeline = _cell_of(arm)
        sample = list(rows.get(arm, ()))
        if rule.kind == "se_ratio":
            out[rule.name] = _s6(rows, entries)
            continue
        if not sample:
            out[rule.name] = {"passed": None, "reason": "not run"}
            continue
        entry = entries.get(Entry(law, n, pipeline).name)
        if rule.kind == "false_alarm" and entry is not None and not entry["enters"]:
            out[rule.name] = {"passed": None, "reason": f"{pipeline} did not enter at n = {n}"}
            continue
        count = len(sample)
        if rule.kind in ("detect", "c1"):
            hits = sum(right_signed(row) for row in sample)
            mean_reference = _pmis_bias(law, n, entries)
            means = mean_interval([row["shipped"]["bias"]["estimate"] for row in sample])
            detect = hits >= DETECT_MIN[count]
            keep = mean_reference is not None and means[1] >= mean_reference / 3.0
            shown = {"hits": hits, "of": count, "cp": clopper_pearson_bounds(hits, count)}
            shown |= {"mean_bias": means, "reference": mean_reference}
            if rule.kind == "detect":
                shown["passed"] = detect
            else:
                shown["passed"] = not detect and not keep  # c1 shows its effect by failing both
            out[rule.name] = shown
        elif rule.kind == "keep":
            mean_reference = _pmis_bias(law, n, entries)
            means = mean_interval([row["shipped"]["bias"]["estimate"] for row in sample])
            out[rule.name] = {
                "mean_bias": means,
                "reference": mean_reference,
                "passed": None if mean_reference is None else means[1] >= mean_reference / 3.0,
            }
        elif rule.kind == "false_alarm":
            fails = sum(confident_fail(row) for row in sample)
            cap = false_alarm_cap(count)
            out[rule.name] = {
                "fails": fails,
                "of": count,
                "cap": cap,
                "cp": clopper_pearson_bounds(fails, count),
                "passed": fails <= cap,
            }
        elif rule.kind == "c2":
            fails = sum(confident_fail(row, plain=True) for row in sample)
            cap = false_alarm_cap(count)
            out[rule.name] = {"plain_fails": fails, "of": count, "cap": cap, "passed": fails > cap}
    return out


def _pmis_bias(law: str, n: int, entries: Mapping[str, Mapping[str, Any]]) -> float | None:
    if (law, n) in PMIS_BIAS:
        return PMIS_BIAS[(law, n)]
    entry = entries.get(Entry(law, n, "P-mis").name)
    return None if entry is None else float(entry["bias"])


def _s6_counted(arm_name: str, entries: Mapping[str, Mapping[str, Any]]) -> bool | None:
    law, n, pipeline = _cell_of(arm_name)
    entry = entries.get(Entry(law, n, pipeline).name)
    if entry is not None:
        if not entry["enters"]:
            return None
        lower, upper = entry["se_ratio"]
    elif (pipeline, law, n) in RECORDED_ENTRIES:
        _, lower, upper = RECORDED_ENTRIES[(pipeline, law, n)]
    else:
        return None
    return bool(BANDS.se_ratio[0] < lower and upper < BANDS.se_ratio[1])


def _s6(
    rows: Mapping[str, Sequence[Mapping[str, Any]]], entries: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    ins = list(rows.get("L1-1000-P-ins", ()))
    if not ins:
        return {"passed": None, "reason": "P-ins not run"}
    below = sum(se_ratio_below(row) for row in ins)
    counts: dict[str, dict[str, Any]] = {}
    within = True
    for arm in RULES[-1].arms[1:]:
        sample = list(rows.get(arm, ()))
        counted = _s6_counted(arm, entries)
        if not sample or counted is None:
            continue
        fails = sum(se_ratio_fail(row) for row in sample)
        cap = false_alarm_cap(len(sample))
        counts[arm] = {"fails": fails, "cap": cap, "counted": counted}
        if counted:
            within = within and fails <= cap
    return {
        "below": below,
        "of": len(ins),
        "counts": counts,
        "passed": below >= S6_MIN and within,
    }


# ---- the runner --------------------------------------------------------------------------------


def _pin_threads() -> None:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


def _done(path: Path, key: str) -> set[int]:
    if not path.exists():
        return set()
    return {json.loads(line)[key] for line in path.read_text().splitlines() if line.strip()}


def _run_tasks(
    tasks: Iterable[tuple[Callable[..., dict[str, Any]], tuple[Any, ...], Path]], jobs: int
) -> None:
    with ProcessPoolExecutor(max_workers=jobs, initializer=_pin_threads) as pool:
        futures = {pool.submit(function, *args): out for function, args, out in tasks}
        for future in as_completed(futures):
            row = future.result()
            with futures[future].open("a") as handle:
                handle.write(json.dumps(row) + "\n")


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def entry_statuses(out: Path) -> dict[str, dict[str, Any]]:
    """Each completed entry's :func:`entry_status`, from its chunks under ``out``."""
    statuses = {}
    for entry in ENTRIES:
        chunks = _read(out / f"{entry.name}.jsonl")
        if len(chunks) * ENTRY_CHUNK < ENTRY_DRAWS:
            continue
        psi = [x for chunk in chunks for x in chunk["psi"]]
        se = [x for chunk in chunks for x in chunk["se"]]
        truth = float(laws.truth(entry.law, slope=SLOPE))
        statuses[entry.name] = entry_status(psi, se, truth)
    return statuses


def run(out: Path, jobs: int) -> None:
    """Run the entries, then every arm whose witness entered; resumable."""
    out.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[Callable[..., dict[str, Any]], tuple[Any, ...], Path]] = []
    for entry in ENTRIES:
        path = out / f"{entry.name}.jsonl"
        done = _done(path, "chunk")
        tasks += [
            (run_entry, (entry, chunk), path)
            for chunk in range(ENTRY_DRAWS // ENTRY_CHUNK)
            if chunk not in done
        ]
    _run_tasks(tasks, jobs)
    statuses = entry_statuses(out)
    tasks = []
    for arm in sorted(ARMS, key=lambda a: -fit_seconds(a.pipeline, a.law, a.n) * a.n):
        status = statuses.get(Entry(arm.law, arm.n, arm.pipeline).name)
        if status is not None and not status["enters"] and arm.pipeline != "P-mis":
            continue
        path = out / f"{arm.name}.jsonl"
        done = _done(path, "index")
        tasks += [
            (run_sample, (arm, index), path) for index in range(arm.count) if index not in done
        ]
    _run_tasks(tasks, jobs)
    summary = verdicts({arm.name: _read(out / f"{arm.name}.jsonl") for arm in ARMS}, statuses)
    (out / "verdicts.json").write_text(
        json.dumps({"entries": statuses, "rules": summary}, indent=1)
    )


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
    """Command line: ``run --out DIR --jobs N`` or ``smoke [--draws R]``."""
    parser = argparse.ArgumentParser(prog="learner_assessment_reassignment")
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    smoker = commands.add_parser("smoke")
    smoker.add_argument("--draws", type=int, default=10)
    arguments = parser.parse_args(argv)
    _pin_threads()
    if arguments.command == "run":
        run(arguments.out, arguments.jobs)
        return
    result = smoke(arguments.draws)
    for name, row in result["rows"].items():
        shown = {k: round(v["estimate"], 3) for k, v in row["shipped"].items()}
        print(name, f"{row['cpu_seconds']:.1f}s", shown, "passed", row["passed"])
    for key, seconds in result["measured"].items():
        print("per fit", key, f"{seconds:.3f}s")
    for n, seconds in result["overhead"].items():
        print("per-sample overhead", n, f"{seconds:.1f}s")
    print("budget at declared seconds (CPU-h):", round(budget()["total"], 1))
    at_measured = budget(result["measured"], result["overhead"])
    print("budget at measured seconds (CPU-h):", round(at_measured["total"], 1))


if __name__ == "__main__":
    main()
