r"""Evidence for the rule on rows of one outcome value (``working-model-few-events``, X343).

The subject is the reported interval of a coefficient of a working model or projection that few rows
decide. Where those rows all have one outcome value the fitted residuals show no noise, and the
standard error leaves it out. The rule withholds the interval when more than a tenth of the variance could lie in such
rows, and labels it from a hundredth. The study asks whether the rule finds the samples in
which the deciding rows are silent and leaves the others alone, whether the intervals it keeps cover, whether the
defect is there without it, and how many good intervals it costs on dense data.

**Laws.** :mod:`tests.studies.working_model_few_events_law` states them. Whether a sample is *silent*, *varies*
or goes *either way* is read from the sample alone (:func:`~tests.studies.working_model_few_events_law.classify`).

=====================  =========================================  ===========================  ==========
cell                   fit                                        thin rows                    gates
=====================  =========================================  ===========================  ==========
``ltmle_group``        ``LTMLE(msm=)``, a cost                    40, a group                  D, C, M
``ltmle_dose``         the same, yes/no                           40 high doses                D, C, M
``ltmle_large_dose``   the same                                   60 high doses                D, C, M
``sdr_dose``           ``SDR(msm=)``                              40 high doses                D, C, M
``ipsi_dose``          ``IPSI(msm=)``                             24 high doses                D, C, M
``survival_dose``      ``LTMLE(msm=)``, two event nodes           40 high doses                D, C, M
``survival_late``      the same, mostly silent at node 2          24 high doses                D, C, M
``survival_early``     the same, a high risk at node 1            40, a group                  D
``hazard_dose``        hazard ``LTMLE(msm=)``, in sample          40 high doses                D, C, M
``hazard_causes``      the same with two causes: a difference     40, a group                  D
``blip_group``         ``BlipProjection``, a cost                 24, a group                  D, C, M
``point_group``        point ``msm``                              24, a group                  D, C, M
``point_dose``         the same                                   24 high doses                D, C, M
``projection_group``   ``effect_modification``                    24, a group                  D, C, M
``continuous_dose``    point ``msm``, a continuous treatment      24, a group                  D, C, M
``score_slope``        ``assess_score()``, the slope              24 high scores               D, C, M
``score_spread``       the same, low scores to .13                24 high scores               D, C, M
``dose_spread``        ``LTMLE(msm=)``, low doses to .3           48 high doses                D, C, M
``clustered_dose``     ``point_dose`` in pairs that share noise   24 high doses                D, C, M
``weighted_dose``      ``point_dose`` with weights                24 high doses                D, C, M
``loss_confounded``    ``LTMLE(msm=)``, confounded                none                         L, 1%
``loss_terms``         ``LTMLE(msm=)``, ten rare modifiers        none                         L, 12%
``loss_nodes``         a hazard fit on 20 nodes, in sample        none                         L, 10%
``average``            averages over eight terms                  none                         reported
``cost_12``            ``ltmle_group``                            12, a group                  reported
``hazard_60_low``      four visits, a lower risk in the group     60, a group                  reported
``hazard_140``         ``rows_hazard`` of the thin-cell study     140, a group                 T
``competing_200``      ``rows_competing`` of that study           200, a group                 T
=====================  =========================================  ===========================  ==========

**Fits.** One split of five folds, except in sample as marked. A replicate draws samples from its own stream until
each target has had an interval under the rule. Its *kept* fit is that one, and its *today* fit is the first one whose
interval the library showed before the rule, whatever the rule says of it. Both are independent draws over the
replicates. ``today`` is the shipped fit read without the record of the outcomes, which is all that the rule
adds, so the declared mutation is the library before X343.

**Gates** (:func:`gate_table`, published as ``gates.csv``), fixed in the plan. The limits are exact 99% ones, each on a fixed number of
fits, and a sample that the run did not fill passes no gate.

* *silent* and *varies* (D): over all attempts that the library showed before, the withheld share is at least
  :attr:`Cell.silent_limit` among the first silent ones, and at most 1% among the first that vary. *classes*: at least 5% of
  those attempts are silent and 5% vary. *bystander*: the intercept, which reads the thin rows through a
  shared slope alone or not at all, is withheld in at most 1% of the ``today`` fits.
* *coverage* (C): the lower limit of the coverage of the first 10,000 kept fits is at least 0.94. There is no upper
  limit, because the kept fits are the ones with an event and run wide.
* *control* (M): the upper limit of the coverage of the first 10,000 ``today`` fits is below 0.95.
* *loss* (L): the upper limit of the withheld share of the first 2,000 ``today`` fits is at most
  :attr:`Cell.loss_limit`.
* T: the gates of :mod:`tests.studies.projection_thin_cells`, on its laws with more thin rows. There
  the rule withholds at most 1% of the attempts, which it does not do at 60 thin rows.

**Red reading,** declared before the run. No red gate moves a cut, a law, a band, a size or a seed.

* A red *silent* or *varies* gate points at the entries or the leading set, in ``survival_early`` at the cap of the
  netting, in ``score_spread`` and ``dose_spread`` at the separated top group, and in ``hazard_causes`` at the map of the
  walk. A red *bystander* points at a loading that reaches the thin rows, and a red *loss* gate at a weight left in the
  loading (``loss_confounded``), at whole rows in place of parts (``loss_terms``) or at the netting (``loss_nodes``). Any
  of these stops the row: the rule goes back to its plan, and the study does not publish it as sound.
* A red *classes* gate, or a decision sample that the run did not fill, is an error in the size of the cell. It says nothing
  about the rule, and the cell reads as not decided.
* A red *coverage* gate points at the reference of few rows, and a red *control* at a law that cannot show the defect.
* In ``hazard_140`` and ``competing_200`` a red *coverage* or *se_ratio* gate points at the variance or the reference of a
  coefficient that few events decide, a red *width* at a correction that reaches the intercept, and a red *withheld*
  at too few thin rows for the rule.
* A red cell is diagnosed before it is published. A diagnosis that finds a defect ends in a repair. Only one that
  finds none moves the study to the ``reporting`` policy, with an owner row for the cell.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd

from cleverly.exceptions import CleverlyError
from cleverly.inference.influence import deciding_reference
from tests.parallel import STUDY_JOBS
from tests.studies import projection_thin_cells as thin
from tests.studies import projection_thin_cells_law as thin_laws
from tests.studies import snmm_near_floor as near
from tests.studies import working_model_few_events_law as laws
from tests.studies.evidence import replication
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.projection_thin_cells import property_cell
from tests.studies.working_model_few_events_law import EITHER, SILENT, VARIES, Law

SEED: Final[int] = 2026122841
RESAMPLING_SEED: Final[int] = 2026122842
#: The root of the property draws; :func:`sample_rng` spawns every attempt from it.
PROPERTY_SEED: Final[int] = 2026122843
#: The root of a smoke's property draws, so a smoke never draws a declared sample.
SMOKE_SEED: Final[int] = 2026122844
#: The root of the pilot, which is no part of the evidence.
PILOT_SEED: Final[int] = 2026122845

SUBJECT: Final[str] = "cleverly-working-model-few-events"
#: The cells of the rule, and those that carry the gates of ``projection-thin-cells``.
FAMILY: Final[str] = "silent_outcome_rule"
THIN_FAMILY: Final[str] = "thin_hazard_calibration"

KEPT, TODAY = "kept", "today"

# ---- the cells -----------------------------------------------------------------------------------

#: The fits that the coverage gate and the control read, the first in the order of the replicates.
SAMPLE: Final[int] = 10_000
LOSS_SAMPLE: Final[int] = 2_000
LEVEL: Final[float] = 0.99
NOMINAL: Final[float] = 0.95
COVERAGE_FLOOR: Final[float] = 0.94
VARIES_LIMIT: Final[float] = 0.01
CLASS_FLOOR: Final[float] = 0.05
#: The kept fits of the two cells with the gates of ``projection-thin-cells``, set by the pilot.
THIN_KEPT: Final[Mapping[str, int]] = {"hazard_140": 60_000, "competing_200": 60_000}


@dataclass(frozen=True)
class Cell:
    """One fit set of the rule.

    Parameters
    ----------
    name : str
        The cell's name.
    code : int
        Its place in the seed stream.
    law : Law
        What it draws and fits.
    targets : tuple of str
        The estimates it reads.
    replicates : int
        The kept fits of each target.
    coverage : bool
        Whether the coverage gate and its control read it.
    silent_limit : float or None
        The least withheld share among silent fits, ``None`` with no decision gate.
    silent_sample, varies_sample : int
        The silent and the varying fits that the decision gates read.
    bystander : str or None
        The intercept, which reads the thin rows through a shared slope alone, or not at all.
    loss_limit : float or None
        The largest withheld share of the intervals shown before, ``None`` with no loss gate.
    """

    name: str
    code: int
    law: Law
    targets: tuple[str, ...] = ("V",)
    replicates: int = SAMPLE
    coverage: bool = False
    silent_limit: float | None = None
    silent_sample: int = 1_500
    varies_sample: int = 8_000
    bystander: str | None = "one"
    loss_limit: float | None = None

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        """The ``(target, reading)`` pairs of the cell, in published order."""
        return tuple((target, reading) for target in self.targets for reading in (KEPT, TODAY))

    def role(self, target: str, reading: str) -> str:
        """``positive`` for a gated row, ``control`` for the mutation, else ``diagnostic``."""
        if reading == TODAY:
            return "control" if self.coverage else "diagnostic"
        gated = self.coverage or self.silent_limit is not None or self.loss_limit is not None
        return "positive" if gated else "diagnostic"

    @property
    def n(self) -> int:
        """The rows of a sample."""
        return self.law.n


def _cells() -> dict[str, Cell]:
    fall = ((0.05, 0.3),)
    both = ((0.05, 0.25), (0.05, 0.25))
    effect = ((0.1, 0.3), (0.9, 0.5))
    # Netting may show a silent node or arm, so these cells ask for a smaller withheld share.
    some = 0.85

    def gated(name: str, code: int, law: Law, limit: float = 0.98, **more: Any) -> Cell:
        return Cell(name, code, law, coverage=True, silent_limit=limit, **more)

    dose = functools.partial(Law, low=0.02)
    cells = [
        gated("ltmle_group", 1, Law("ltmle", 600, 40, ((0.05, 0.5),), cost=1.0)),
        gated("ltmle_dose", 2, dose("ltmle", 600, 40, fall)),
        gated("ltmle_large_dose", 3, dose("ltmle", 600, 60, ((0.03, 0.3),))),
        gated("sdr_dose", 4, dose("sdr", 600, 40, fall)),
        # The fits that go either way are in neither sample, so more replicates fill them.
        gated("ipsi_dose", 5, dose("ipsi", 600, 24, fall), replicates=16_000),
        gated("survival_dose", 6, dose("survival", 1_000, 40, both), some),
        gated("survival_late", 7, dose("survival", 1_000, 24, ((0.15, 0.15), (0.05, 0.15))), some),
        Cell(
            "survival_early", 8, Law("survival", 1_000, 40, ((0.2, 0.05), (0.1, 0.1))),
            replicates=4_500, silent_limit=0.45, silent_sample=500, varies_sample=3_000,
        ),
        gated("hazard_dose", 9, dose("hazard", 1_000, 40, both), some),
        Cell(
            "hazard_causes", 10, Law("causes", 1_000, 40, ((0.05, 0.25), (0.25, 0.25))),
            targets=("V_apart",), replicates=4_500, silent_limit=some, varies_sample=3_000,
        ),
        # A yes/no outcome that is constant in one arm refuses this fit, so the outcome is a cost. A
        # first law had one uniform on 0.5 to 1.5. There the old intervals covered .955 of 5,000 pilot
        # fits, .878 of the silent ones, because the others ran wide, and the control could not fail.
        gated("blip_group", 11, Law("blip", 600, 24, effect, cost=0.1)),
        gated("point_group", 12, Law("point", 600, 24, ((0.05, 0.5),))),
        gated("point_dose", 13, dose("point", 600, 24, fall)),
        gated("projection_group", 14, Law("projection", 600, 24, effect)),
        gated("continuous_dose", 15, Law("continuous", 600, 24, ((0.05, 0.35),))),
        gated("score_slope", 16, dose("score", 2_000, 24, ((0.02, 0.4), (0.12, 0.4)))),
        gated(
            "score_spread", 17,
            Law("score", 2_000, 24, ((0.02, 0.05), (0.12, 0.05)), low=0.13), some,
        ),
        # Doses spread to 0.3 leave no coefficient that the high ones do not reach.
        gated(
            "dose_spread", 18, Law("ltmle", 2_000, 48, ((0.09, 0.03),), low=0.3),
            replicates=16_000, bystander=None,
        ),
        gated("clustered_dose", 19, dose("point", 600, 24, fall, clustered=True)),
        gated("weighted_dose", 20, dose("point", 600, 24, fall, weighted=True)),
        Cell(
            "loss_confounded", 21, Law("confounded", 4_000, prevalence=0.5),
            targets=("d", "V"), replicates=LOSS_SAMPLE, bystander=None, loss_limit=0.01,
        ),
        Cell(
            "loss_terms", 22,
            Law("terms", 1_000, risks=((0.03, 0.03),), prevalence=0.2, terms=10),
            targets=("d", "B1"), replicates=LOSS_SAMPLE, bystander=None, loss_limit=0.12,
        ),
        Cell(
            "loss_nodes", 23,
            Law("nodes", 1_000, risks=((0.005, 0.005),), prevalence=0.3, nodes=20),
            targets=("d", "V"), replicates=LOSS_SAMPLE, bystander=None, loss_limit=0.10,
        ),
        Cell(
            "average", 24, Law("average", 600, risks=((0.05, 0.05),)),
            targets=("one", "d"), bystander=None,
        ),
        Cell("cost_12", 25, Law("ltmle", 600, 12, ((0.1, 0.5),), cost=1.0)),
        Cell(
            "hazard_60_low", 26, Law("visits", 2_000, 60, shift=-0.8),
            targets=("V", "a_V"), bystander=None,
        ),
    ]  # fmt: skip
    return {cell.name: cell for cell in cells}


CELLS: Final[Mapping[str, Cell]] = _cells()

#: The laws of ``projection-thin-cells`` with more thin rows, under its gates.
THIN_CELLS: Final[Mapping[str, thin.Cell]] = {
    "hazard_140": thin.Cell(
        "hazard_140", "thin", 31, THIN_KEPT["hazard_140"], thin_laws.Law("hazard", 140, cross_fit=False),
        ("V", "a_V"), widths=("one",),
    ),
    "competing_200": thin.Cell(
        "competing_200", "thin", 32, THIN_KEPT["competing_200"],
        thin_laws.Law("hazard", 200, causes=2, cross_fit=False),
        ("V_1", "a_V_1", "V_2", "a_V_2"), widths=("one_1", "one_2"),
    ),
}  # fmt: skip

PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    family: tuple(property_cell(cell.name, *pair) for cell in cells.values() for pair in cell.pairs)
    for family, cells in ((FAMILY, CELLS), (THIN_FAMILY, THIN_CELLS))
}

# ---- one replicate -------------------------------------------------------------------------------

#: Why an attempt has no interval of a target that the rule could withhold: a refusal of the fit, or an
#: interval that the library withheld before the rule.
LOST: Final[tuple[str, ...]] = ("one_value", *near.REFUSALS, "unclassified", "withheld_before")
#: Attempts after which a replicate stops the run.
MAX_ATTEMPTS: Final[int] = 400
CLASSES: Final[tuple[str, ...]] = (SILENT, EITHER, VARIES)


def _code_of(cell: str) -> int:
    return CELLS[cell].code if cell in CELLS else THIN_CELLS[cell].code


def sample_rng(cell: str, replicate: int, attempt: int, root: int = PROPERTY_SEED) -> Any:
    """The generator of one attempt: a function of its key alone, 128 bits wide."""
    sequence = np.random.SeedSequence(entropy=root, spawn_key=(_code_of(cell), replicate, attempt))
    return np.random.default_rng(sequence)


def refusal_kind(error: CleverlyError) -> str:
    """The kind of a refusal, from its message."""
    if "holds one outcome value" in str(error):
        return "one_value"
    return near.refusal_kind(error)


def before(estimate: Any) -> dict[str, float] | None:
    """The interval that the library reported before the rule, ``None`` when it showed none.

    The rule adds the record of the outcomes to what decides an estimate, and nothing else, so an
    estimate without that record is the one of the library before.
    """
    if estimate.inference == "truncated_cumulative_plugin":
        return None
    parts = tuple(
        dataclasses.replace(part, design=dataclasses.replace(part.design, outcomes=()))
        for part in estimate.deciding
    )
    withheld, df = deciding_reference(parts)
    if withheld is not None:
        return None
    # Every rule of the interval but this one stays, as the skew-widened limits of a cost do. The
    # clustered cell has 300 clusters, which alone give the normal reference.
    clustered = estimate.n_clusters < estimate.n
    plain = dataclasses.replace(
        estimate,
        deciding=parts,
        inference="influence_curve",
        reference_df=df if clustered else None,
        deciding_df=None if clustered else df,
    )
    std_error, low, high = reported_inference(plain)
    return {
        "estimate": float(plain.psi),
        "std_error": std_error,
        "low": low,
        "high": high,
        "pvalue": float(plain.pvalue),
        "df": math.nan if df is None else df,
        "rows": min(float(part.row_count) for part in parts),
        "share": max(float(part.silent_share) for part in estimate.deciding),
    }


@dataclass
class Target:
    """What one replicate keeps of a target, and what it counted on the way.

    Parameters
    ----------
    today, kept : dict or None
        The readings of the first fit that showed the interval before the rule, and under it.
    withheld_today : bool
        Whether the rule withholds the ``today`` fit.
    attempts : int
        The samples drawn up to the kept fit.
    case : str
        The class of the kept fit's sample.
    withheld : dict
        The fits that the rule withheld, by the class of their sample.
    lost : dict
        The attempts with nothing for the rule to withhold, by reason.
    bystander_today : bool
        Whether the rule withholds the bystander of the ``today`` fit.
    """

    today: dict[str, float] | None = None
    kept: dict[str, float] | None = None
    withheld_today: bool = False
    attempts: int = 0
    case: str = VARIES
    withheld: dict[str, int] = dataclasses.field(default_factory=lambda: dict.fromkeys(CLASSES, 0))
    lost: dict[str, int] = dataclasses.field(default_factory=lambda: dict.fromkeys(LOST, 0))
    bystander_today: bool = False


def _rule_withholds(estimate: Any) -> bool:
    return not estimate.supplies_inference and before(estimate) is not None


def replicate_of(cell: Cell, rngs: Callable[[int], Any]) -> dict[str, Target]:
    """Every target of one replicate, from samples drawn until each has an interval under the rule.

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
    out = {target: Target() for target in cell.targets}
    for attempt in range(MAX_ATTEMPTS):
        open_ = {name: item for name, item in out.items() if item.kept is None}
        if not open_:
            return out
        for item in open_.values():
            item.attempts += 1
        frame = laws.draw(cell.law, rngs(attempt))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimates = laws.estimates(cell.law, laws.fit(cell.law, frame))
        except CleverlyError as error:
            for item in open_.values():
                item.lost[refusal_kind(error)] += 1
            continue
        case = laws.classify(cell.law, frame)
        aside = cell.bystander is not None and _rule_withholds(estimates[cell.bystander])
        for name, item in open_.items():
            estimate = estimates[name]
            reading = before(estimate)
            if reading is None:
                item.lost["withheld_before"] += 1
                continue
            shown = bool(estimate.supplies_inference)
            if item.today is None:
                item.today, item.withheld_today, item.bystander_today = reading, not shown, aside
            if shown:
                item.kept, item.case = reading, case
            else:
                item.withheld[case] += 1
    if any(item.kept is None for item in out.values()):
        raise AssertionError(f"{cell.name}: no interval in {MAX_ATTEMPTS} attempts")
    return out


# ---- the gates and the tables --------------------------------------------------------------------

GATE_COLUMNS: Final[tuple[str, ...]] = near.GATE_COLUMNS


def cell_of(name: str) -> tuple[Any, str, str]:
    """The cell, target and reading of a published property cell of either family."""
    own, target, reading = name.split("__")
    return (CELLS[own] if own in CELLS else THIN_CELLS[own]), target, reading


def thin_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows of the two cells that carry the gates of ``projection-thin-cells``."""
    return rows.loc[rows["property"] == THIN_FAMILY]


def decisions(rows: pd.DataFrame, case: str) -> np.ndarray:
    """Whether the rule withheld each fit of a class that showed its interval before, in stream order.

    ``rows`` are the kept rows of one target in the order of the replicates. The attempts of a
    replicate end with its kept fit, so the withheld ones come first. A count below 0, which only a
    perturbed table holds, counts as 0.
    """
    withheld = np.maximum(rows[f"withheld_{case}"].to_numpy(int), 0)
    shown = (rows["case"] == CLASSES.index(case)).to_numpy(int)
    pattern = np.tile([1, 0], len(rows))
    return np.repeat(pattern, np.column_stack([withheld, shown]).ravel())


def _share_gate(
    gate: str, name: str, hits: Any, size: int, band: tuple[float, float]
) -> tuple[Any, ...]:
    """The exact 99% limits of the share of the first ``size`` fits, held to ``band``.

    A sample that the run did not fill decides nothing.
    """
    taken = np.asarray(hits)[:size]
    value, low, high = math.nan, 0.0, 1.0
    if len(taken):
        interval = clopper_pearson(int(taken.sum()), len(taken), confidence_level=LEVEL)
        value, low, high = float(taken.mean()), interval.low, interval.high
    passed = len(taken) == size and low >= band[0] and high <= band[1]
    return gate, name, value, low, high, *band, passed


def _decision_gates(cell: Cell, name: str, rows: pd.DataFrame) -> list[tuple[Any, ...]]:
    assert cell.silent_limit is not None
    found = {case: decisions(rows, case) for case in CLASSES}
    out = [
        _share_gate(SILENT, name, found[SILENT], cell.silent_sample, (cell.silent_limit, 1.0)),
        _share_gate(VARIES, name, found[VARIES], cell.varies_sample, (0.0, VARIES_LIMIT)),
    ]
    total = sum(map(len, found.values()))
    least = min(len(found[SILENT]), len(found[VARIES])) / total
    out.append(("classes", name, least, math.nan, math.nan, CLASS_FLOOR, 1.0, least >= CLASS_FLOOR))
    if cell.bystander is not None:
        # One fit for each replicate, the ``today`` one, so the sample is fixed.
        read = rows["bystander_today"]
        out.append(_share_gate("bystander", name, read, cell.replicates, (0.0, VARIES_LIMIT)))
    return out


def gate_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every declared gate on the property rows: one row per gate and property cell."""
    ordered = rows.loc[rows["property"] == FAMILY].sort_values("replicate", kind="stable")
    groups = {str(name): group for name, group in ordered.groupby("cell", sort=False)}
    out: list[tuple[Any, ...]] = []
    for cell in CELLS.values():
        for target in cell.targets:
            kept, today = (property_cell(cell.name, target, own) for own in (KEPT, TODAY))
            if cell.silent_limit is not None:
                out += _decision_gates(cell, kept, groups[kept])
            if cell.coverage:
                for gate, own, band in (
                    ("coverage", kept, (COVERAGE_FLOOR, 1.0)),
                    ("control", today, (0.0, NOMINAL)),
                ):
                    out.append(_share_gate(gate, own, groups[own]["covered"], SAMPLE, band))
            if cell.loss_limit is not None:
                read = groups[today]["withheld"]
                out.append(_share_gate("loss", kept, read, LOSS_SAMPLE, (0.0, cell.loss_limit)))
    table = pd.DataFrame(out, columns=list(GATE_COLUMNS))
    others = thin.gate_table(thin_rows(rows), THIN_CELLS, STUDY)
    held = thin_rows(rows).groupby("cell").size()
    for at, name in enumerate(others["cell"]):
        if held[name] != cell_of(name)[0].kept:
            others.loc[at, "passed"] = False
    return pd.concat([table, others], ignore_index=True)


def decision_table(rows: pd.DataFrame) -> pd.DataFrame:
    """What the rule does in each cell of its family, one row per target.

    The shares are over all attempts whose interval the library showed before the rule. The coverages are those of
    the ``today`` fits, of the ones that the rule withholds and keeps among them, and of the kept fits.
    """
    groups = {str(name): group for name, group in rows.groupby("cell", sort=False)}
    out = []
    for cell in CELLS.values():
        for target in cell.targets:
            kept = groups[property_cell(cell.name, target, KEPT)]
            today = groups[property_cell(cell.name, target, TODAY)]
            withheld = today["withheld"].to_numpy(bool)
            covered = today["covered"].to_numpy()
            attempts = int(kept["fit_attempts"].sum())
            hidden = sum(int(kept[f"withheld_{case}"].sum()) for case in CLASSES)
            record: dict[str, Any] = {
                "cell": cell.name, "target": target, "kept": len(kept), "attempts": attempts,
                "median_rows": float(kept["deciding_rows"].median()),
            }  # fmt: skip
            thin.share(record, "withheld", hidden, hidden + len(kept))
            for case in CLASSES:
                found = decisions(kept, case)
                record[f"{case}_fits"] = len(found)
                thin.share(record, f"withheld_{case}", int(found.sum()), len(found))
            labelled = (kept["silent_share"] > 0.01).sum()
            thin.share(record, "labelled", int(labelled), len(kept))
            thin.share(record, "covered_today", int(covered.sum()), len(covered))
            thin.share(
                record, "covered_withheld", int(covered[withheld].sum()), int(withheld.sum())
            )
            thin.share(record, "covered_kept", int(kept["covered"].sum()), len(kept))
            for reason in LOST:
                thin.share(record, f"lost_{reason}", int(kept[f"lost_{reason}"].sum()), attempts)
            out.append(record)
    return pd.DataFrame(out)


def attempt_table(rows: pd.DataFrame) -> pd.DataFrame:
    """What the coverage of the two larger thin cells leaves out."""
    return thin.attempt_table(thin_rows(rows), THIN_CELLS)


# ---- the record and the primary phase ------------------------------------------------------------

#: The primary phase: the gated coefficients of the two larger thin cells, on this study's replicate
#: seeds. It reads the shared truth gates (bias, a 0.90 coverage floor), as every study does. The other
#: cells condition on an event, which moves the mean of the kept estimates by design.
PRIMARY_REPLICATES: Final[int] = 2_000
PRIMARY_N: Final[int] = 2_000
GATES_FILE: Final[str] = thin.GATES_FILE
ATTEMPTS_FILE: Final[str] = thin.ATTEMPTS_FILE
DECISIONS_FILE: Final[str] = "decisions.csv"

SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {
    name: cell.gated for name, cell in THIN_CELLS.items()
}

STUDY = StudyRecord(
    name="working models whose deciding rows show one outcome value",
    slug="working-model-few-events",
    artifacts=ROOT / "tests" / "canonical" / "working_model_few_events",
    document="docs/technical-reference/method-evidence/working-model-few-events.md",
    anchor="working-models-whose-deciding-rows-show-one-outcome-value",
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
        "tests/studies/working_model_few_events.py",
        "tests/studies/working_model_few_events_law.py",
        "tests/studies/working_model_few_events_properties.py",
        "tests/studies/projection_thin_cells.py",
        "tests/studies/projection_thin_cells_law.py",
        "tests/studies/snmm_near_floor.py",
        "tests/studies/snmm_cell_floor.py",
        "tests/studies/known_sample_weights_law.py",
        "tests/studies/known_sample_weights_pilot.py",
        "tests/studies/repeated_sizing.py",
    ),
    runner_module="tests.studies.working_model_few_events",
    properties_module="tests.studies.working_model_few_events_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_FILE, ATTEMPTS_FILE, DECISIONS_FILE),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": f"one split of {laws.N_FOLDS} folds; the hazard fits in sample",
    "learners": "GLM regressions on the terms of the law; a declared treatment mechanism where one fits",
    "kept_fit": "the first attempt of the replicate's stream with an interval under the rule",
    "control": "the first attempt with an interval before the rule, read without the rule",
    "cells": {
        cell.name: {
            "law": dataclasses.asdict(cell.law),
            "targets": list(cell.targets),
            "replicates": cell.replicates,
            "coverage": cell.coverage,
            "silent_limit": cell.silent_limit,
            "loss_limit": cell.loss_limit,
        }
        for cell in CELLS.values()
    },
    "thin_cells": {
        cell.name: {"thin_rows": cell.law.thin, "kept": cell.kept, "gated": list(cell.gated)}
        for cell in THIN_CELLS.values()
    },
    "coverage_floor": COVERAGE_FLOOR,
    "varies_limit": VARIES_LIMIT,
    "class_floor": CLASS_FLOOR,
    "withheld_limit": thin.WITHHELD_LIMIT,
}


def _primary_rng(seed: int, attempt: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(attempt,)))


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt's sample under one replicate seed, and the scenario's truths."""
    cell = THIN_CELLS[scenario]
    if n != cell.n:
        raise ValueError(f"{scenario} is declared at n = {cell.n}, not {n}")
    truths = {name: thin.truth_of(cell, name) for name in SCENARIOS[scenario]}
    return thin_laws.draw(cell.law, _primary_rng(seed, 0)), truths


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt of primary replication ``replicate``, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(scenario: str, replicate: int) -> list[dict[str, Any]]:
    """The replication rows of one primary kept fit."""
    cell = THIN_CELLS[scenario]
    seed = replicate_seed(STUDY, scenario, replicate)
    kept = thin.kept_fit(cell, functools.partial(_primary_rng, seed))
    return [
        thin.primary_row(
            SUBJECT, cell, replicate, name, thin.truth_of(cell, name),
            kept.readings[name, thin.SHIPPED],
        )
        for name in SCENARIOS[scenario]
    ]  # fmt: skip


def _primary_draw(key: tuple[str, int, int]) -> pd.DataFrame:
    """The first attempt's sample, drawn outside the fit so that a defect of the law stops the run."""
    return draw_from_seed(key[0], key[2], replicate_seed(STUDY, key[0], key[1]))[0]


def _primary_fit(key: tuple[str, int, int], drawn: Any) -> list[dict[str, Any]]:
    return primary_rows(key[0], key[1])


def shard_keys(replicates: int, shard: tuple[int, int] | None = None) -> list[tuple[str, int]]:
    """The ``(scenario, replicate)`` keys of a run, or of one shard of it."""
    return [
        (scenario, index)
        for scenario in SCENARIOS
        for index in range(replicates)
        if replication.in_shard(index, shard)
    ]


def draw_and_fit(
    *,
    replicates: int,
    n: int,
    n_jobs: int = STUDY_JOBS,
    shard: tuple[int, int] | None = None,
) -> replication.PhaseResult:
    """Fit every declared primary replication, or one shard of them, one checkpoint per key."""
    if n != PRIMARY_N:
        raise ValueError(f"the study is declared at n = {PRIMARY_N}, not {n}")
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario, index in shard_keys(replicates, shard)],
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
    "THIN_CELLS",
    "attempt_table",
    "decision_table",
    "draw_and_fit",
    "gate_table",
    "shard_keys",
]
