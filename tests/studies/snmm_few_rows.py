r"""Evidence for SNMM intervals that few rows, or rare events, decide (``snmm-few-rows``, X327).

The subject is the reported interval of :class:`~cleverly.longitudinal.StructuralNestedMean` on data
without clusters. An estimate reads a Student t at the degrees of freedom of the rows that decide it,
its curve carries a leverage correction that is exact under unequal weights, and it is withheld where
the deciding rows cannot show its variance: fewer than half an event behind it, or more than 10% of its
working variance in cells whose outcome never varies. The study asks two questions. Does a 95%
interval that is shown cover 0.95 where few rows decide it, about 6 to 34 at equal weights and down to
3 under unequal ones? And is an estimate withheld exactly
where its deciding rows hold one outcome value?

**Laws.** Every law has n = 2,000, two nodes and five folds in one split, with ``GLM`` nuisances.
``A1`` is Bernoulli and ``A2`` is balanced where ``A1 = 0``. Where ``A1 = 1`` it takes one level except
in the *thin rows*. The thin rows are chosen before the outcome's noise, so the truths are exact.

====================  ==========================================================  =========  =========
cell                  law                                                         thin rows  kept fits
====================  ==========================================================  =========  =========
``rare0``             the laws of the near-floor study: continuous outcome,       6 or more  30,000
``rare1``, ``r04b``   thin at A2 = 0, at A2 = 1, and with a normal W                         each
``binary0``           binary outcome, risk 0.3 to 0.75, thin at A2 = 0            22         60,000
``binary1``           the same, thin at A2 = 1                                    22         60,000
``weighted34``        continuous, lognormal weights with log SD 0.5, thin at 0    34         30,000
``weighted12``        the same with log SD 1                                      12         20,000
``silent0``           binary, risk 0.05 to 0.14, thin at A2 = 0                   12         10,000
``silent1``           the same, thin at A2 = 1                                    12         10,000
``silent40``          binary, risk 0.02 to 0.065, thin at A2 = 1                  40         10,000
``silent_continuous`` a cost that is positive with chance 0.1; blip features      12         10,000
                      A1 and L2
``silent_dose``       binary, risk 0.05 + 0.05 dose; doses 0.9 to 1.1 in the      12         10,000
                      thin rows and 0 to 0.02 elsewhere
``saturated``         binary, risk 0.02 (1 + A2 / 2); eight node-2 coefficients   none       10,000
                      of three binary modifiers; the average effect of A2
``weighted_binary``   ``binary0`` with weights of log SD 1                        30         10,000
``weighted_events``   binary, risk 0.1 to 0.235, weights of log SD 1, thin at 1   20         10,000
``skewed``            continuous, centred exponential noise, thin at A2 = 0       12         10,000
====================  ==========================================================  =========  =========

**Fits.** An attempt *returns* when the fit raises no refusal. A *kept fit* returns and shows the
interval of every estimate the cell reads. Replicate ``r`` of a cell draws attempts ``0, 1, ...`` from
its own stream until one is kept, so the kept fits are independent draws from the law given that event.
``attempts.csv`` publishes what they leave out, and ``decisions.csv`` what the rule did on every
returned attempt. The condition moves the estimates of the silent cells: a kept fit has an event in the
thin rows, and in the pilot that shifted their mean by up to 0.7 of their standard deviation
(``silent0``). The coverage of such a cell is that of the shown intervals, not of all samples. One fit
lost to an error that is no refusal turns every gated row of its cell red.

**Readings.** ``shipped`` is the reported interval on the kept fit. ``uncorrected`` is the first-order
curve of the kept fit at its own degrees of freedom. ``former`` is the interval before this rule, on the
replicate's first returned attempt whether or not the rule withholds it: no deciding rows, no
withholding, and the earlier leverage correction, which is exact at one node with equal weights.

The coverage of a cell is that of fits that show every estimate it reads. ``decisions.csv`` also gives
the coverage of each estimate over every returned attempt that shows it, whatever the others do.

**Gates** (:func:`gate_table`, published as ``gates.csv``), fixed in the plan.

* *coverage*: on the two thin estimates of ``rare0``, ``rare1``, ``r04b``, ``binary0``, ``binary1`` and
  ``weighted34`` the exact 99% interval lies inside [0.94, 0.97]. On ``weighted12`` and the silent
  cells, where the interval is expected to cover too much, its lower end is at least 0.94.
* *se_ratio*: the 99% bootstrap interval of the root-mean-square SE over the SD of the estimate lies
  inside [0.93, 1.07], on the same cells without the silent ones.
* *decision*: on the silent cells, over every returned attempt, an estimate is withheld if and only if
  the thin rows hold one outcome value. ``silent_continuous`` states no verdict on coverage, because a
  cost is skewed.
* *cases*: on the same cells, at least :data:`LEAST_CASES` of the returned attempts have thin rows of
  one outcome value, and at least as many have thin rows that vary. Without both kinds the decision
  gate has nothing to decide. ``decisions.csv`` publishes the share of the constant samples that a fit
  refused.
* *control*: the 99% upper limit of a control lies below 0.95, and the control covers less than the
  shipped interval. ``uncorrected`` is the control on the three laws of the near-floor study, and
  ``former`` on ``silent0``, ``silent1``, ``silent40``, ``silent_dose`` and the first blip of
  ``weighted12``.
* *refusals*: at most :data:`UNCLASSIFIED_LIMIT` of a gated cell's attempts refuse for a reason
  that no entry names.

**What the gates cannot see.** On the silent cells the ``former`` control tests the withholding alone:
it fails through the samples of one outcome value, and on the others its interval covers as much as the
shipped one. On the calibrated cells other than ``weighted12`` an interval without the deciding rows'
Student t covers 0.946 to 0.954 and would pass too. Only ``weighted12`` is sensitive to that reference,
and its control changes the leverage root and the reference together.

Every other row is reported with no verdict. ``saturated``, ``weighted_binary``, ``weighted_events``
and ``skewed`` measure documented limits of the rule.

**Red reading,** declared before the run. Red coverage with a green SE ratio points at the degrees of
freedom or the skew term. A red SE ratio points at the leverage root. A red decision points at the
flags of the outcome, and red coverage on a silent cell at the leverage root or at a decision that let a
constant sample through. A red control means that the study cannot see its defect. None moves a band, a size, a law or a seed.

**Comparator.** None. EconML's ``DynamicDML`` has a sandwich variance without a leverage correction, and
no package reports this interval.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd

from cleverly._inference_status import SPARSE_ARM_STATUS
from cleverly.exceptions import CleverlyError
from cleverly.learners import GLM
from cleverly.longitudinal import StructuralNestedMean, structural
from tests.parallel import STUDY_JOBS
from tests.studies import snmm_near_floor as near
from tests.studies.evidence import replication
from tests.studies.evidence.inference import Interval, clopper_pearson
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference, reported_pvalue
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SEED: Final[int] = 2026122531
RESAMPLING_SEED: Final[int] = 2026122532
#: The root of the property draws; :func:`sample_rng` spawns every attempt from it.
PROPERTY_SEED: Final[int] = 2026122533
#: The root of a smoke's property draws, so a smoke never draws a declared sample.
SMOKE_SEED: Final[int] = 2026122534
#: The root of the sizing pilot, which is no part of the evidence.
PILOT_SEED: Final[int] = 2026122535

SUBJECT: Final[str] = "cleverly-snmm-few-rows"
FAMILY: Final[str] = "few_rows_calibration"
N: Final[int] = 2_000
N_FOLDS: Final[int] = 5

# ---- the laws ------------------------------------------------------------------------------------

#: The library's name of each estimate a cell reads.
ESTIMATES: Final[Mapping[str, str]] = {
    "first": "blip[A1:1:intercept]",
    "modifier": "blip[A2:1:A1]",
    "contrast": "ate_regimen[a vs n]",
    "feature": "blip[A2:1:L2]",
    "dose": "blip[A2:dose:intercept]",
}


@dataclass(frozen=True)
class Law:
    """One law of the two-node design with a fixed number of thin rows.

    Parameters
    ----------
    thin : int
        The thin rows. 0 for the laws of the near-floor study, which draw their own.
    level : int
        The level of A2 that the thin rows take.
    outcome : {"near", "normal", "exponential", "binary", "cost", "dose", "saturated"}
        The outcome, or a law with its own treatment.
    base, scale : float
        A binary outcome has risk ``base + scale (0.1 W + 0.1 A1 + A2 (0.1 + 0.15 A1))``.
    log_weight_sd : float
        The SD of the log weights; 0 for no weights.
    """

    thin: int
    level: int
    outcome: str
    base: float = 0.0
    scale: float = 0.0
    log_weight_sd: float = 0.0

    @property
    def family(self) -> str:
        """The outcome family of the fit."""
        return "binomial" if self.outcome in ("binary", "dose", "saturated") else "gaussian"


LAWS: Final[Mapping[str, Law]] = {
    "rare0": Law(0, 0, "near"),
    "rare1": Law(0, 1, "near"),
    "r04b": Law(0, 0, "near"),
    "binary0": Law(22, 0, "binary", 0.3, 1.0),
    "binary1": Law(22, 1, "binary", 0.3, 1.0),
    "weighted34": Law(34, 0, "normal", log_weight_sd=0.5),
    "weighted12": Law(12, 0, "normal", log_weight_sd=1.0),
    "silent0": Law(12, 0, "binary", 0.05, 0.2),
    "silent1": Law(12, 1, "binary", 0.05, 0.2),
    "silent40": Law(40, 1, "binary", 0.02, 0.1),
    "silent_continuous": Law(12, 1, "cost"),
    "silent_dose": Law(12, 1, "dose", 0.05, 0.05),
    "saturated": Law(0, 1, "saturated", 0.02, 0.5),
    "weighted_binary": Law(30, 0, "binary", 0.3, 1.0, 1.0),
    "weighted_events": Law(20, 1, "binary", 0.1, 0.3, 1.0),
    "skewed": Law(12, 0, "exponential"),
}
#: The chance of a positive cost, and the largest dose outside the thin rows.
COST_CHANCE: Final[float] = 0.1
LOW_DOSE: Final[float] = 0.02
#: The binary modifiers of ``saturated``, and every product of them.
MODIFIERS: Final[tuple[str, ...]] = ("M1", "M2", "M3")
SATURATED: Final[tuple[Any, ...]] = (
    *MODIFIERS, ("M1", "M2"), ("M1", "M3"), ("M2", "M3"), MODIFIERS,
)  # fmt: skip


def _two_node(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    """The in-class treatments and history, with exactly ``law.thin`` rows at the thin level."""
    states = near._states()
    w, a, b = states.T
    treated = 0.25 + 0.5 * w
    hit = (a == 1) & (b == law.level)
    thin = 0.5 * treated * hit
    rest = 0.5 * np.where(a == 1, treated * ~hit, 0.5 * (1.0 - treated))
    chosen = rng.permutation(
        np.r_[
            rng.choice(8, law.thin, p=thin / thin.sum()),
            rng.choice(8, N - law.thin, p=rest / rest.sum()),
        ]
    )
    w, a, b = states[chosen].T
    l2 = w + a + rng.normal(size=N)
    if law.outcome == "binary":
        y = (rng.random(N) < risk(law, w, a, b)).astype(float)
    else:
        noise = rng.normal(size=N) if law.outcome == "normal" else rng.exponential(size=N) - 1.0
        y = w + l2 + a + (0.5 + 0.7 * a) * b + noise
    frame = pd.DataFrame({"W": w, "A1": a.astype(int), "L2": l2, "A2": b.astype(int), "Y": y})
    if law.log_weight_sd:
        frame["weight"] = rng.lognormal(0.0, law.log_weight_sd, N)
    return frame


def risk(law: Law, w: Any, a: Any, b: Any) -> Any:
    """The risk of a binary outcome of the two-node design."""
    return law.base + law.scale * (0.1 * w + 0.1 * a + b * (0.1 + 0.15 * a))


def _cost(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    """A zero-inflated cost that no treatment moves."""
    a = rng.integers(0, 2, N)
    b = np.where(a == 1, 0, rng.integers(0, 2, N))
    b[rng.choice(np.flatnonzero(a == 1), law.thin, replace=False)] = 1
    y = np.where(rng.random(N) < COST_CHANCE, rng.exponential(size=N), 0.0)
    return pd.DataFrame(
        {"W": rng.normal(size=N), "A1": a, "L2": rng.normal(size=N), "A2": b, "Y": y}
    )


def _dose(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    """A randomized dose, 0 for about half the other rows."""
    low = np.maximum(rng.uniform(-LOW_DOSE, LOW_DOSE, N - law.thin), 0.0)
    dose = rng.permutation(np.r_[rng.uniform(0.9, 1.1, law.thin), low])
    return pd.DataFrame(
        {
            "W": rng.normal(size=N),
            "A1": rng.integers(0, 2, N),
            "L2": rng.normal(size=N),
            "A2": dose,
            "Y": (rng.random(N) < law.base + law.scale * dose).astype(float),
        }
    )


def _saturated(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    """Randomized treatments and modifiers, with a rare outcome that only A2 moves."""
    frame = pd.DataFrame(rng.integers(0, 2, (N, 5)), columns=[*MODIFIERS, "A1", "A2"])
    chance = law.base * (1.0 + law.scale * frame["A2"].to_numpy())
    return frame.assign(
        W=rng.normal(size=N),
        L2=rng.normal(size=N),
        Y=(rng.random(N) < chance).astype(float),
    )


def draw_law(name: str, rng: np.random.Generator) -> pd.DataFrame:
    """One sample of a law."""
    law = LAWS[name]
    if law.outcome == "near":
        return near._r04b(rng) if name == "r04b" else near._in_class(rng, law.level)
    own = {"cost": _cost, "dose": _dose, "saturated": _saturated}
    return own.get(law.outcome, _two_node)(law, rng)


def truths(name: str) -> dict[str, float]:
    """The truth of every estimate that a cell of the law reads."""
    law = LAWS[name]
    if law.outcome == "binary":
        return {
            "first": 0.1 * law.scale,
            "modifier": 0.15 * law.scale,
            "contrast": 0.35 * law.scale,
        }
    if law.outcome == "cost":
        return {"modifier": 0.0, "feature": 0.0}
    if law.outcome == "dose":
        return {"dose": law.scale}
    if law.outcome == "saturated":
        return {"contrast": law.base * law.scale}
    return {"first": 2.0, "modifier": 0.7, "contrast": 3.2}


def thin_rows(name: str, frame: pd.DataFrame) -> np.ndarray:
    """The rows that decide the thin estimates; none for ``saturated``."""
    law = LAWS[name]
    if law.outcome == "saturated":
        return np.zeros(len(frame), dtype=bool)
    if law.outcome == "dose":
        return np.asarray(frame["A2"].to_numpy() > 0.5)
    return np.asarray((frame["A1"] == 1) & (frame["A2"] == law.level))


# ---- the cells -----------------------------------------------------------------------------------

EARLY: Final[tuple[str, ...]] = ("first", "modifier")
LATE: Final[tuple[str, ...]] = ("modifier", "contrast")

#: The three readings of a replicate.
SHIPPED: Final[str] = "shipped"
UNCORRECTED: Final[str] = "uncorrected"
FORMER: Final[str] = "former"


@dataclass(frozen=True)
class Cell:
    """One fit set.

    Parameters
    ----------
    name : str
        The cell and its law.
    kept : int
        Its kept fits.
    estimates : tuple of str
        The estimates it reads. A kept fit shows the interval of each.
    code : int
        Its seed key.
    band : tuple of float or None
        What the 99% interval of the shipped coverage must lie inside, ``None`` for no verdict.
    calibrated : bool
        Whether the SE ratio is gated.
    decided : tuple of str
        The estimates whose withholding is gated.
    controls : dict
        The estimates of each control reading that a gate reads.
    """

    name: str
    kept: int
    estimates: tuple[str, ...]
    code: int
    band: tuple[float, float] | None = None
    calibrated: bool = False
    decided: tuple[str, ...] = ()
    controls: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)

    @property
    def law(self) -> Law:
        """The law of the cell."""
        return LAWS[self.name]


TWO_SIDED: Final[tuple[float, float]] = (0.94, 0.97)
LOWER: Final[tuple[float, float]] = (0.94, 1.0)
SE_RATIO_BAND: Final[tuple[float, float]] = (0.93, 1.07)
NOMINAL: Final[float] = 0.95
UNCLASSIFIED_LIMIT: Final[float] = 0.01
#: The least share of a decision cell's returned attempts whose thin rows hold one outcome value, and
#: the least share whose thin rows vary. The declared laws give 0.076 to 0.36 and more than 0.6.
LEAST_CASES: Final[float] = 0.05

NEAR_KEPT: Final[int] = 30_000
BINARY_KEPT: Final[int] = 60_000
HEAVY_KEPT: Final[int] = 20_000
KEPT: Final[int] = 10_000


def _cells() -> dict[str, Cell]:
    def calibrated(name: str, kept: int, estimates: tuple[str, ...], code: int) -> Cell:
        controls = {UNCORRECTED: estimates} if LAWS[name].outcome == "near" else {}
        return Cell(name, kept, estimates, code, TWO_SIDED, True, controls=controls)

    def silent(name: str, estimates: tuple[str, ...], code: int) -> Cell:
        return Cell(
            name, KEPT, estimates, code, LOWER, decided=estimates, controls={FORMER: estimates}
        )

    cells = [
        calibrated("rare0", NEAR_KEPT, EARLY, 1),
        calibrated("rare1", NEAR_KEPT, LATE, 2),
        calibrated("r04b", NEAR_KEPT, EARLY, 3),
        calibrated("binary0", BINARY_KEPT, EARLY, 4),
        calibrated("binary1", BINARY_KEPT, LATE, 5),
        calibrated("weighted34", NEAR_KEPT, EARLY, 6),
        Cell("weighted12", HEAVY_KEPT, EARLY, 7, LOWER, True, controls={FORMER: ("first",)}),
        silent("silent0", EARLY, 8),
        silent("silent1", LATE, 9),
        silent("silent40", LATE, 10),
        Cell("silent_continuous", KEPT, ("modifier", "feature"), 11, decided=("modifier",)),
        silent("silent_dose", ("dose",), 12),
        Cell("saturated", KEPT, ("contrast",), 13),
        Cell("weighted_binary", KEPT, EARLY, 14),
        Cell("weighted_events", KEPT, LATE, 15),
        Cell("skewed", KEPT, EARLY, 16),
    ]
    return {cell.name: cell for cell in cells}


CELLS: Final[Mapping[str, Cell]] = _cells()


def readings_of(cell: Cell) -> tuple[tuple[str, str], ...]:
    """The ``(estimate, reading)`` pairs of a cell, in published order.

    The former interval is published for every estimate outside the laws of the near-floor study,
    which measured it there.
    """
    second = UNCORRECTED if cell.law.outcome == "near" else FORMER
    return tuple((name, reading) for reading in (SHIPPED, second) for name in cell.estimates)


def property_cell(cell: str, estimate: str, reading: str = SHIPPED) -> str:
    """The published name of one reading of one estimate."""
    return f"{cell}__{estimate}__{reading}"


def split_name(name: str) -> tuple[Cell, str, str]:
    """The cell, the estimate and the reading of a published name."""
    cell, estimate, reading = name.split("__")
    return CELLS[cell], estimate, reading


def role_of(cell: Cell, estimate: str, reading: str) -> str:
    """``positive`` for a gated row, ``control`` for a gated control, else ``diagnostic``."""
    if reading == SHIPPED:
        gated = cell.band is not None or estimate in cell.decided
        return "positive" if gated else "diagnostic"
    return "control" if estimate in cell.controls.get(reading, ()) else "diagnostic"


PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(
        property_cell(cell.name, *reading)
        for cell in CELLS.values()
        for reading in readings_of(cell)
    )
}

# ---- one kept fit --------------------------------------------------------------------------------

#: Every reason an attempt is not kept. ``withheld`` is a fit that returns with an estimate of the
#: cell withheld.
LOST: Final[tuple[str, ...]] = (*near.REFUSALS, "unclassified", "withheld")
#: Attempts after which a replicate stops the run. ``rare1`` keeps about 39% of its attempts.
MAX_ATTEMPTS: Final[int] = 400


def sample_rng(
    cell: str, replicate: int, attempt: int, root: int = PROPERTY_SEED
) -> np.random.Generator:
    """The generator of one attempt: a function of its key alone, 128 bits wide."""
    sequence = np.random.SeedSequence(
        entropy=root, spawn_key=(CELLS[cell].code, replicate, attempt)
    )
    return np.random.default_rng(sequence)


def fit(cell: Cell, frame: pd.DataFrame, random_state: int) -> Any:
    """The declared fit of ``cell``."""
    law = cell.law
    baseline = ["W", *MODIFIERS] if law.outcome == "saturated" else ["W"]
    features: tuple[Any, ...] = {
        "cost": ("A1", "L2"),
        "dose": (),
        "saturated": SATURATED,
    }.get(law.outcome, ("A1",))
    regimens: dict[str, Any] | None = {"a": 1, "n": 0}
    if law.outcome == "saturated":
        regimens = {"a": [0, 1], "n": [0, 0]}
    elif law.outcome in ("cost", "dose"):
        # A blip of a time-varying covariate has no regimen contrast, and a dose needs none.
        regimens = None
    extra: dict[str, Any] = {"weights": "weight"} if "weight" in frame else {}
    if law.outcome == "dose":
        extra["continuous_treatment"] = ["A2"]
    model = StructuralNestedMean(
        regimens,
        reference=None if regimens is None else "n",
        blip_features={1: [], 2: list(features)},
        outcome_learner=GLM(family=law.family),
        treatment_learner=GLM(family="binomial"),
        regression_learner=GLM(family="gaussian"),
        n_folds=N_FOLDS,
        random_state=random_state,
        simultaneous=False,
    )
    return model.fit(
        frame,
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=baseline,
        time_varying=[[], ["L2"]],
        family=law.family,
        **extra,
    )


@contextlib.contextmanager
def residual_designs() -> Iterator[dict[tuple[int, int], np.ndarray]]:
    """The residual designs ``(t, j)`` of the last fit in the block, which a result does not keep."""
    seen: dict[tuple[int, int], np.ndarray] = {}
    real = structural.corrected_scores

    def reading(leverage: Any, *arguments: Any) -> Any:
        seen.clear()
        seen.update(leverage.z_res)
        return real(leverage, *arguments)

    structural.corrected_scores = reading
    try:
        yield seen
    finally:
        structural.corrected_scores = real


def pulls(record: Any, z_res: Mapping[tuple[int, int], np.ndarray]) -> np.ndarray:
    r"""The ``(n, 2, 2)`` pull :math:`H_i` of each row on its own two node residuals.

    Entry ``(s, t)`` is :math:`\frac{w_i}{n} \sum_{j \ge s} \tilde Z_{s,j,i}^\top (G^{-1})_{jt}
    \tilde Z_{t,t,i}`, which is 0 below the diagonal.
    """
    n = record.weights.shape[0]
    inverse = np.linalg.inv(record.gram)
    blocks = [slice(*pair) for pair in zip(record.offsets[:-1], record.offsets[1:], strict=True)]
    out = np.zeros((n, 2, 2))
    for s, t in ((0, 0), (0, 1), (1, 1)):
        reach = sum(z_res[s + 1, j + 1] @ inverse[blocks[j], blocks[t]] for j in range(s, t + 1))
        out[:, s, t] = record.weights * np.sum(reach * z_res[t + 1, t + 1], axis=1) / n
    return out


def former_residuals(pull: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    r""":math:`(I - H_i)^{-1/2} r_i` with the principal root, for upper triangular ``2 x 2`` pulls."""
    first = np.sqrt(1.0 - pull[:, 0, 0])
    second = np.sqrt(1.0 - pull[:, 1, 1])
    later = residuals[:, 1] / second
    earlier = (residuals[:, 0] + pull[:, 0, 1] / (first + second) * later) / first
    return np.column_stack([earlier, later])


def former_curve(result: Any, name: str, z_res: Mapping[tuple[int, int], np.ndarray]) -> np.ndarray:
    r"""The curve of ``name`` under the earlier correction :math:`(I - H_i)^{-1/2}`.

    It took the variance that a fit takes from a row as the row's pull, which holds at one node with
    equal weights. ``z_res`` are the residual designs of the fit (:func:`residual_designs`).
    """
    record = result._repeats[0].reference_design
    parts, own = record._curve_parts({name: 1.0})
    corrected = own.copy()
    corrected[:, :2] = former_residuals(pulls(record, z_res), own[:, :2])
    return np.asarray(np.sum(parts * corrected, axis=1))


def former(
    result: Any, name: str, frame: pd.DataFrame, z_res: Mapping[tuple[int, int], np.ndarray]
) -> Any:
    """The estimate ``name`` as the library reported it before this rule."""
    plain = dataclasses.replace(result[name], deciding_df=None)
    return near.rebuilt(plain, former_curve(result, name, z_res), frame)


#: What the rule did with one estimate, counted over the returned attempts of a replicate.
#: ``shown_covers`` counts the attempts that show it with an interval that holds the truth.
DECISIONS: Final[tuple[str, ...]] = ("withheld", "mismatched", "labelled", "shown_covers")


@dataclass(frozen=True)
class Kept:
    """One kept fit: its readings, its attempts, and the decisions on every returned attempt.

    ``constant`` counts the returned attempts whose thin rows hold one outcome value, and
    ``constant_refused`` the refused ones.
    """

    readings: Mapping[tuple[str, str], Mapping[str, float]]
    attempts: int
    lost: Mapping[str, int]
    returned: int
    constant: int
    constant_refused: int
    decisions: Mapping[tuple[str, str], int]


def _reading(estimate: Any) -> dict[str, float]:
    std_error, low, high = reported_inference(estimate)
    deciding = estimate.deciding_df
    return {
        "estimate": float(estimate.psi),
        "std_error": std_error,
        "low": low,
        "high": high,
        "pvalue": reported_pvalue(estimate),
        "deciding": math.nan if deciding is None else float(deciding) + 1.0,
    }


def kept_fit(cell: Cell, rngs: Any) -> Kept:
    """The first attempt that is kept, with what happened on the attempts before it.

    Parameters
    ----------
    cell : Cell
        The fit set.
    rngs : Callable
        ``rngs(attempt)`` is the generator of that attempt.

    Raises
    ------
    AssertionError
        After :data:`MAX_ATTEMPTS`, which stops the run.
    """
    names = {short: ESTIMATES[short] for short in cell.estimates}
    second = {reading for _, reading in readings_of(cell)} - {SHIPPED}
    readings: dict[tuple[str, str], dict[str, float]] = {}
    lost = dict.fromkeys(LOST, 0)
    decisions = dict.fromkeys(((short, kind) for short in names for kind in DECISIONS), 0)
    truth = truths(cell.name)
    returned = constant = refused = 0
    for attempt in range(MAX_ATTEMPTS):
        rng = rngs(attempt)
        frame = draw_law(cell.name, rng)
        thin = frame["Y"].to_numpy()[thin_rows(cell.name, frame)]
        one_value = bool(thin.size) and bool(np.all(thin == thin[0]))
        try:
            with warnings.catch_warnings(), residual_designs() as z_res:
                warnings.simplefilter("ignore")
                result = fit(cell, frame, int(rng.integers(2**31)))
        except CleverlyError as error:
            lost[near.refusal_kind(error)] += 1
            refused += one_value
            continue
        constant += one_value
        for short, name in names.items():
            estimate = result[name]
            hidden = not estimate.supplies_inference
            decisions[short, "withheld"] += hidden
            decisions[short, "mismatched"] += hidden != one_value
            decisions[short, "labelled"] += estimate.inference == SPARSE_ARM_STATUS
            if not hidden:
                _, low, high = reported_inference(estimate)
                decisions[short, "shown_covers"] += low <= truth[short] <= high
            if FORMER in second and returned == 0:
                readings[short, FORMER] = _reading(former(result, name, frame, z_res))
        returned += 1
        if not all(result[name].supplies_inference for name in names.values()):
            lost["withheld"] += 1
            continue
        for short, name in names.items():
            readings[short, SHIPPED] = _reading(result[name])
            if UNCORRECTED in second:
                readings[short, UNCORRECTED] = _reading(near.uncorrected(result, name, frame))
        return Kept(readings, attempt + 1, lost, returned, constant, refused, decisions)
    raise AssertionError(f"{cell.name}: no attempt of {MAX_ATTEMPTS} was kept; lost {lost}")


# ---- the gates and the readings ------------------------------------------------------------------

GATE_COLUMNS: Final[tuple[str, ...]] = (
    "gate", "cell", "value", "ci_lower", "ci_upper", "limit_low", "limit_high", "passed",
)  # fmt: skip


def gate_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every declared gate on the property rows: one row per gate and property cell.

    Parameters
    ----------
    rows : pandas.DataFrame
        The property rows, with the side columns of the properties module.

    Returns
    -------
    pandas.DataFrame
        :data:`GATE_COLUMNS`. ``cell`` is the property cell the gate decides.
    """
    level = STUDY.margins.confidence_level
    groups = dict(tuple(rows.groupby("cell", sort=False)))
    out: list[tuple[Any, ...]] = []

    def coverage(name: str) -> tuple[float, Interval]:
        hits = groups[name]["covered"].to_numpy()
        interval = clopper_pearson(int(hits.sum()), len(hits), confidence_level=level)
        return float(hits.mean()), interval

    for name, group in groups.items():
        cell, estimate, reading = split_name(str(name))
        role = role_of(cell, estimate, reading)
        if role == "diagnostic":
            continue
        value, interval = coverage(str(name))
        if role == "control":
            shipped, _ = coverage(property_cell(cell.name, estimate))
            out.append(
                ("control", name, value, interval.low, interval.high, math.nan, NOMINAL,
                 interval.high < NOMINAL and value < shipped)
            )  # fmt: skip
            continue
        if cell.band is not None:
            low, high = cell.band
            out.append(
                ("coverage", name, value, interval.low, interval.high, low, high,
                 interval.within(low, high))
            )  # fmt: skip
        if cell.calibrated:
            psi, se = group["estimate"].to_numpy(float), group["std_error"].to_numpy(float)
            ratio = near.rms_ratio_interval(
                psi, se, seed=stream_seed(STUDY, "rms_ratio", str(name))
            )
            out.append(
                ("se_ratio", name, near.rms_ratio(psi, se), ratio.low, ratio.high, *SE_RATIO_BAND,
                 ratio.within(*SE_RATIO_BAND))
            )  # fmt: skip
        if estimate in cell.decided:
            share = float(group["mismatched"].sum()) / float(group["returned"].sum())
            out.append(("decision", name, share, math.nan, math.nan, math.nan, 0.0, share == 0.0))
            constant = float(group["constant"].sum()) / float(group["returned"].sum())
            fewer = min(constant, 1.0 - constant)
            out.append(
                ("cases", name, fewer, math.nan, math.nan, LEAST_CASES, math.nan,
                 fewer >= LEAST_CASES)
            )  # fmt: skip
        share = float(group["lost_unclassified"].sum()) / float(group["fit_attempts"].sum())
        out.append(
            ("refusals", name, share, math.nan, math.nan, math.nan, UNCLASSIFIED_LIMIT,
             share <= UNCLASSIFIED_LIMIT)
        )  # fmt: skip
    return pd.DataFrame(out, columns=list(GATE_COLUMNS))


def _share(record: dict[str, Any], name: str, count: float, total: int) -> None:
    value = count / total
    record[f"share_{name}"] = value
    record[f"se_{name}"] = math.sqrt(value * (1 - value) / total)


def attempt_table(rows: pd.DataFrame) -> pd.DataFrame:
    """What each fit set's coverage leaves out, one row per fit set.

    ``share_<reason>`` is over the attempts, and each ``se_`` column is the binomial Monte Carlo
    error of its share.
    """
    out = []
    for cell in CELLS.values():
        group = rows.loc[rows["cell"] == property_cell(cell.name, cell.estimates[0])]
        if group.empty:
            raise RuntimeError(f"no rows for {cell.name}")
        kept, attempts = len(group), int(group["fit_attempts"].sum())
        record: dict[str, Any] = {"cell": cell.name, "kept": kept, "attempts": attempts}
        _share(record, "kept", kept, attempts)
        for reason in LOST:
            _share(record, reason, int(group[f"lost_{reason}"].sum()), attempts)
        out.append(record)
    return pd.DataFrame(out)


def decision_table(rows: pd.DataFrame) -> pd.DataFrame:
    """What the rule did on every returned attempt, one row per cell and estimate.

    ``share_constant`` is the share of returned attempts whose thin rows hold one outcome value, and
    ``share_mismatched`` the share where the estimate's withholding differs from it. The second is
    published for the estimates with a decision gate, because nothing else is meant to match.
    ``share_shown_covers`` is the coverage over the returned attempts that show the estimate, and
    ``share_constant_refused`` the share of the samples with one outcome value that raised a refusal.
    ``median_deciding`` is the median count of deciding rows over the kept fits that read a t, and
    ``share_t`` the share of kept fits that do.
    """
    out = []
    groups = dict(tuple(rows.groupby("cell", sort=False)))
    for cell in CELLS.values():
        for estimate in cell.estimates:
            group = groups[property_cell(cell.name, estimate)]
            returned = int(group["returned"].sum())
            record: dict[str, Any] = {
                "cell": cell.name,
                "estimate": estimate,
                "returned": returned,
            }
            counts = {kind: int(group[kind].sum()) for kind in ("constant", *DECISIONS)}
            for kind, count in counts.items():
                shown = returned - counts["withheld"]
                _share(record, kind, count, shown if kind == "shown_covers" else returned)
            refused = int(group["constant_refused"].sum())
            if refused + counts["constant"]:
                _share(record, "constant_refused", refused, refused + counts["constant"])
            else:
                record["share_constant_refused"] = record["se_constant_refused"] = math.nan
            if estimate not in cell.decided:
                record["share_mismatched"] = record["se_mismatched"] = math.nan
            _share(record, "t", int(group["deciding"].notna().sum()), len(group))
            record["median_deciding"] = float(group["deciding"].median())
            out.append(record)
    return pd.DataFrame(out)


# ---- the record and the primary phase ------------------------------------------------------------

#: The primary phase: the thin estimates of the calibrated cells, on this study's replicate seeds. It
#: reads the shared truth gates (bias, a 0.90 coverage floor), as every study does.
PRIMARY_CELLS: Final[tuple[str, ...]] = tuple(
    name for name, cell in CELLS.items() if cell.band == TWO_SIDED
)
PRIMARY_REPLICATES: Final[int] = 2_000
PRIMARY_N: Final[int] = N
GATES_FILE: Final[str] = "gates.csv"
ATTEMPTS_FILE: Final[str] = "attempts.csv"
DECISIONS_FILE: Final[str] = "decisions.csv"
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {
    name: tuple(ESTIMATES[target] for target in CELLS[name].estimates) for name in PRIMARY_CELLS
}

STUDY = StudyRecord(
    name="structural nested mean model with few deciding rows",
    slug="snmm-few-rows",
    artifacts=ROOT / "tests" / "canonical" / "snmm_few_rows",
    document="docs/technical-reference/method-evidence/snmm-few-rows.md",
    anchor="structural-nested-mean-model-with-few-deciding-rows",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=SUBJECT,
    reference=None,
    failure_bound={SUBJECT: 0.01},
    calibration_efficiency_ratio=False,
    modules=(
        "tests/studies/snmm_few_rows.py",
        "tests/studies/snmm_few_rows_properties.py",
        "tests/studies/snmm_near_floor.py",
        "tests/studies/snmm_cell_floor.py",
        "tests/studies/known_sample_weights_law.py",
        "tests/studies/known_sample_weights_pilot.py",
        "tests/studies/repeated_sizing.py",
    ),
    runner_module="tests.studies.snmm_few_rows",
    properties_module="tests.studies.snmm_few_rows_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_FILE, ATTEMPTS_FILE, DECISIONS_FILE),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": f"StructuralNestedMean, n_folds={N_FOLDS}, one split, simultaneous=False",
    "learners": "GLM outcome, treatment and sequential regressions",
    "kept_fit": "the first attempt of the replicate's stream that shows every estimate it reads",
    "cells": {
        cell.name: {
            "law": dataclasses.asdict(cell.law),
            "kept": cell.kept,
            "estimates": list(cell.estimates),
            "coverage_band": None if cell.band is None else list(cell.band),
            "decided": list(cell.decided),
            "controls": {reading: list(names) for reading, names in cell.controls.items()},
        }
        for cell in CELLS.values()
    },
    "se_ratio_band": list(SE_RATIO_BAND),
    "unclassified_limit": UNCLASSIFIED_LIMIT,
}


def _primary_rng(seed: int, attempt: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(attempt,)))


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt's sample under one replicate seed, and the scenario's truths.

    A replicate whose first attempt is lost goes on to the attempts that :func:`primary_rows`
    spawns from the same seed.
    """
    if n != N:
        raise ValueError(f"{scenario} is declared at n = {N}, not {n}")
    values = truths(scenario)
    frame = draw_law(scenario, _primary_rng(seed, 0))
    return frame, {ESTIMATES[name]: values[name] for name in CELLS[scenario].estimates}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt of primary replication ``replicate``, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(scenario: str, replicate: int) -> list[dict[str, Any]]:
    """The replication rows of one primary kept fit."""
    cell = CELLS[scenario]
    seed = replicate_seed(STUDY, scenario, replicate)
    kept = kept_fit(cell, functools.partial(_primary_rng, seed))
    values = truths(scenario)
    rows = []
    for name in cell.estimates:
        reading = kept.readings[name, SHIPPED]
        rows.append(
            {
                "implementation": SUBJECT,
                "scenario": scenario,
                "replicate": replicate,
                "n": N,
                "estimand": ESTIMATES[name],
                "truth": values[name],
                "estimate": reading["estimate"],
                "inference_estimate": reading["estimate"],
                "std_error": reading["std_error"],
                "ci_lower": reading["low"],
                "ci_upper": reading["high"],
                "inference_scale": "identity",
                "covered": int(reading["low"] <= values[name] <= reading["high"]),
                "initial_estimate": math.nan,
            }
        )
    return rows


def _primary_draw(key: tuple[str, int, int]) -> pd.DataFrame:
    """The first attempt's sample, drawn outside the fit so that a defect of the law stops the run."""
    return draw_from_seed(key[0], key[2], replicate_seed(STUDY, key[0], key[1]))[0]


def _primary_fit(key: tuple[str, int, int], drawn: Any) -> list[dict[str, Any]]:
    return primary_rows(key[0], key[1])


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Fit every declared primary replication, one checkpoint per key."""
    if n != PRIMARY_N:
        raise ValueError(f"the study is declared at n = {PRIMARY_N}, not {n}")
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario in SCENARIOS for index in range(replicates)],
        _primary_fit,
        draw=_primary_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=SUBJECT,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    rows = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])


__all__ = [
    "CELLS",
    "PROPERTY_CELLS",
    "STUDY",
    "attempt_table",
    "decision_table",
    "draw_and_fit",
    "gate_table",
]
