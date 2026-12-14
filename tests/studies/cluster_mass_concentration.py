r"""The registered study ``cluster-mass-concentration`` (X151-F1 plan section 8, with 4a).

The study reads the shipped effective-count rule (the lead of development study D2) on D2's laws,
designs and cells, on its own seed streams, through the library's own label, variance and
interval. :mod:`tests.studies.cluster_mass_concentration_laws` holds the laws and fits;
:mod:`tests.studies.cluster_mass_concentration_rule` recomputes the rule's components from each
influence curve for the G0 comparison and the G4 mutations. Every number this module reads from
D2 is in ``cluster_mass_concentration_inputs.json`` (:data:`INPUTS`), which records D2's truths,
its lead readings and its mutation readings (plans repository, ``rows/X151/fixes/F1/d2/``).

**Cells** (:data:`CELLS`): D2's 61 cells, laws and estimands unchanged, at the registered ``R``
of plan 4a and study review 1: 4,000 on the fixed-size calibration cells, 12,000 on
``re+_fewlarge``, 24,000 on ``ltmle_re+_ltmle5`` (the ``Krho_ik - 1`` witness), the random-size
``R`` that gives about 4,000 expected supported replicates from D2's share, 8,000 on
``iid_pois20_J100`` (sized on the point probability, below), 2,000 on ``ctk4_equal40`` and on
``ltmle_iid_giant0.5`` (the "no condition" witness), and 1,000 on the other withheld and
relabelled cells.

**Label.** A replicate's label is the library's inference status: ``influence_curve`` is
``supported``, ``few_cluster_plugin`` and ``few_cluster_estimand_plugin`` (below the
estimand's floor) the plug-in, ``no_cluster_variance_plugin`` withheld,
``concentrated_psu_plugin`` the JK1 concentrated PSU, and a fit whose ``std_error`` raises
:class:`~cleverly.exceptions.CapabilityError` with no withheld status is a boundary replicate. A
replicate covers when it is supported and the library's interval holds the truth.

**Readings** (:func:`reading_type`), fixed by D2's supported share and never by this run's:

- ``all``: a fixed-size reading supported in at least 95% of D2's replicates, read by G1 over
  every replicate (a replicate that is not supported does not cover and leaves the SE ratio),
  with SE ratio :math:`\sqrt{\overline{se^2}}/\mathrm{sd}(\hat\psi)`;
- ``supported``: a fixed-size reading at a D2 share from 0.5 to 0.95, or a random-size one at
  0.5 or more, read by G1 over its supported replicates with SE ratio :math:`1/\mathrm{sd}(z)`,
  :math:`z` the normal quantile of the studentised error under the replicate's own reference;
- ``safety``: a D2 share in (0, 0.5): the supported coverage's 99% upper end is at least 0.935,
  reported below two supported replicates. The four arm means of ``iid_geom_J20`` and
  ``iid_lnorm1_J20`` (D2 shares 0.015 and 0.029) are read as one pooled safety reading,
  :data:`POOL` (plan 4a, (D-d); :func:`pool_reading`), on about 450 supported replicates;
- ``label``: a D2 share of 0, read by G2 and G3 only.

Every ATT reading is reported under X151-F4, the non-ATT readings of ``iid_mix6`` and
``iid_mix30`` under X151-F5, and the three readings of ``jk1_iid_lnorm1_J60`` under
:data:`JK1_OWNER` (:func:`owner`); none gates. F1 adds only a status to the JK1 path (plan
section 6), so that cell gates through its label, by G3's share. Errored replicates leave every
denominator and are counted; a cell above :data:`ERROR_FLAG` errored is flagged for diagnosis.

**G1** (:func:`g1`). With the SE ratio's 99% percentile bootstrap interval ``[lo, hi]``
(:data:`B` multinomial resamples) and the coverage's exact 99% interval ``[clo, chi]``, a reading
passes when ``lo >= 0.93``, ``clo >= 0.92`` and it is calibrated (``hi <= 1.07``), conservative
(``1 < lo <= 1.07``) or finite-sample red (``lo <= 1 <= hi`` and ``chi >= 0.95``). Anything else
is red, which goes to diagnosis and never to a rerun. (D-c): a reading whose library variance is
the pre-fix variance ``v0`` to :data:`SAME_TOL` in every replicate it reads, and which fails only
because ``lo > 1.07`` with ``clo >= 0.92``, is today's reading, owned by X151-F3 (:data:`F3_CELLS`)
or X151-F6 (every other cell); it neither fails nor passes. The nine :data:`AT_RISK` readings,
where D2 puts real mass beyond 1.07 on V3's variance, have a route declared before the run: a red
only because ``lo > 1.07``, with ``clo >= 0.92``, is published as "conservative by up to X%"
(``X`` from ``hi``) under :data:`AT_RISK_OWNER` and does not fail G1; their coverage and
anti-conservative clauses gate in full.

**Gates** (:func:`summarize` prints every one and the verdict):

- **G0** (:data:`G0_CELLS`): the library label equals the pre-fix rule's
  (:func:`~tests.studies.cluster_mass_concentration_rule.today`) in at least :data:`LABEL_SHARE`
  of replicates, and the library variance equals ``v0`` to :data:`SAME_TOL` in every replicate
  (boundary replicates counted and left out); their readings gate under G1.
- **G1**: every gating ``all`` and ``supported`` reading passes G1, and every gating ``safety``
  reading, the pool included, its coverage clause. A red pool goes to diagnosis under
  :data:`POOL_OWNER`: the label of those replicates is F1's rule.
- **G2** (:data:`G2_CELLS`): every non-ATT estimand is not supported in at least
  :data:`LABEL_SHARE` of replicates; :data:`G2_PSU` reads ``concentrated_psu_plugin`` in at least
  :data:`LABEL_SHARE`.
- **G3** (:data:`G3_CELLS`): the ATE (the LTMLE contrast) is supported in at least
  :data:`LABEL_SHARE`; :data:`G3_SHARE_CELLS` (with :data:`JK1_CELL`) in at least D2's share less
  :data:`G3_SLACK`.
- **G4** (:data:`~tests.studies.cluster_mass_concentration_rule.MUTATIONS`): each counted
  mutation fires at its witness (:func:`mutation_reading`). A witness is read over all replicates
  where D2's mutated share is at least 0.95 (a boundary replicate, where the library withholds its
  variance, does not cover), over its supported replicates by G1 from 0.5, and below 0.5 on the
  anti-conservative clauses only. :func:`power` recomputes each mutation's power from D2's
  reading at the witness's ``R``, and the declaration requires at least :data:`MIN_POWER`.

**Family.** Each gating reading has three pass probabilities (:func:`forecasts`, printed by
``plan``), by the same simulation as :func:`power`: the posterior predictive at its ``R``, which
draws the truth from D2's reading and then this run's noise; the probability with the truth at
D2's point (:func:`_point_pass`, exact), which only this run's noise moves; and the predictive at
:data:`LIMIT_SCALE` times ``R``, the part no ``R`` removes. ``R`` is sized on the point
probability: every gating reading outside :data:`AT_RISK` reaches at least
:data:`POINT_READING` at D2's point (``iid_pois20_J100`` EY1 needs 5,200 and runs at 8,000), and
their product, the point family (:func:`point_family`), is 0.973 against the bar
:data:`POINT_FAMILY`. The predictive family (:func:`family`), 0.39 over its 85 gating readings
and the pool, is the declared expected-red forecast, not a gate: D2's own posterior width, at
``R = 2,000``, is what no ``R`` here removes, and an :data:`AT_RISK` reading's pass probability
falls as ``R`` rises, because a large run reads a true ratio above 1.07 as red. Its lowest terms:
``iid_lnorm1_J30`` EY1 0.86, ``cv_fewlarge`` ATE 0.89 and the pool 0.88 (D2's 162 of 174 =
0.931, below 0.935), then ``iid_pois20_J100`` EY1 0.93. A red reading goes to diagnosis, never to
a rerun, as plan 4a declares.

**Seeds.** Replicate ``r`` of cell ``c`` spawns three children of
``SeedSequence([crc32("cmc:" + c), r])`` (:func:`seed_sequence`, :func:`replicate_seeds`): the
draw's generator, the LTMLE law's integer seed and the point fit's fold seed. The bootstrap of
each reading draws from ``crc32("cmc-boot|<cell>|<est>")``, the power simulation from
:data:`POWER_SEED`.

**Checkpoints.** ``run`` writes each unit of :data:`UNIT` replicates atomically to
``<output>/<head12>/<cell>/<a>-<b>.npz``, keyed by the git HEAD it ran at, and skips units whose
file exists. The run guard refuses a dirty tree; ``--smoke`` permits it, with ``--cells`` and
``--reps``, under ``smoke-<head12>``. ``summarize`` refuses, with
:class:`~cleverly.exceptions.DataError`, units from more than one HEAD and incomplete cells unless
``--allow-partial``.

**Cost.** 241,800 replicates: 196,600 point fits at 0.141 CPU-seconds, 39,800 LTMLE fits at
0.109 and 5,400 JK1 fits at 0.170 (:data:`COST`), about 9.2 core-hours, 2.29 a shard of four.

.. code-block:: bash

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      python -m tests.studies.cluster_mass_concentration run --output <dir> --shard 1/4 --jobs 4
    python -m tests.studies.cluster_mass_concentration status --output <dir> --shard 1/4
    python -m tests.studies.cluster_mass_concentration plan --shards 4
    python -m tests.studies.cluster_mass_concentration summarize --output <dir> --json <file>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import warnings
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Final

import numpy as np
from scipy import stats

from cleverly.exceptions import DataError
from cleverly.utils.quantiles import beta_quantile
from tests.studies import cluster_mass_concentration_laws as laws
from tests.studies import cluster_mass_concentration_rule as rule

STUDY: Final[str] = "cluster-mass-concentration"
#: D2's truths and readings (module docstring).
INPUTS: Final[Path] = Path(__file__).with_name("cluster_mass_concentration_inputs.json")
#: The replicate seed stream's prefix; no other study hashes it.
SEED_PREFIX: Final[str] = "cmc:"
#: The bootstrap stream's prefix.
BOOT_PREFIX: Final[str] = "cmc-boot"
#: The power and family simulations' seed.
POWER_SEED: Final[int] = 20261209
#: Draws of the power and family simulations.
POWER_DRAWS: Final[int] = 200_000
#: Replicates per checkpoint unit; every registered ``R`` is a multiple of it.
UNIT: Final[int] = 200
#: Bootstrap resamples of each SE-ratio interval.
B: Final[int] = 2000
#: A cell with more errored replicates than this share is flagged for diagnosis.
ERROR_FLAG: Final[float] = 0.005
#: The relative tolerance of the variance identities (G0, (D-c)).
SAME_TOL: Final[float] = 1e-12
#: The label share of G0, G2 and G3.
LABEL_SHARE: Final[float] = 0.99
#: G3's allowance below D2's share on :data:`G3_SHARE_CELLS`.
G3_SLACK: Final[float] = 0.05
#: The smallest power a counted mutation may have at its witness's ``R``.
MIN_POWER: Final[float] = 0.90
#: The G1 band, coverage floor, finite-sample-red coverage and coverage upper-end bar.
BAND: Final[tuple[float, float]] = (0.93, 1.07)
COVERAGE_FLOOR: Final[float] = 0.92
FINITE_SAMPLE_COVERAGE: Final[float] = 0.95
UPPER_END: Final[float] = 0.935
#: The two-sided level of every interval a reading reads.
CONFIDENCE: Final[float] = 0.99
Z_CONF: Final[float] = float(stats.norm.ppf(0.5 + CONFIDENCE / 2))

POINT: Final[tuple[str, ...]] = ("ate", "ey1", "ey0")
ATT: Final[tuple[str, ...]] = ("ate", "ey1", "ey0", "att")
LTMLE: Final[tuple[str, ...]] = (
    "ate_regimen[always vs never]",
    "ey_regimen[always]",
    "ey_regimen[never]",
)
CONTRAST: Final[str] = LTMLE[0]
#: The floors D2 recorded; a replicate reads the library's ``estimand_floor`` where it reports
#: one, JK1 cells :data:`~tests.studies.cluster_mass_concentration_rule.JK1_FLOOR`.
FLOORS: Final[dict[str, int]] = {"ate": 9, "ey1": 15, "ey0": 15, "att": 15} | {
    LTMLE[0]: 4,
    LTMLE[1]: 9,
    LTMLE[2]: 9,
}
#: CPU seconds per replicate by kind: the ``R``-weighted mean of three replicates of every cell,
#: one core, ``OMP_NUM_THREADS=1``, after warm-up, components included (2026-12-09, 4-core
#: development container). The shard balance and ``plan``'s cost read them.
COST: Final[dict[str, float]] = {"point": 0.141, "ltmle": 0.109, "jk1": 0.170}

RANDOM_DESIGNS: Final[frozenset[str]] = frozenset(
    {"geom_J20", "geom_J50", "lnorm1_J20", "lnorm1_J30", "lnorm1_J50", "lnorm1.5_J50"}
    | {"pois20_J100", "unif2_18_J10", "lnorm1_J60"}
)
F3_CELLS: Final[frozenset[str]] = frozenset({"iid_floor9", "iid_floor10"})
MIX_CELLS: Final[frozenset[str]] = frozenset({"iid_mix6", "iid_mix30"})
G0_CELLS: Final[tuple[str, ...]] = (
    "iid_equal100",
    "re_equal100",
    "re+_equal100",
    "cv_equal100",
    "iid_equal201",
    "iid_floor9",
    "iid_floor10",
)
G2_CELLS: Final[tuple[str, ...]] = (
    "iid_giant0.5",
    "iid_giant0.7",
    "iid_giant0.9",
    "re_giant0.5",
    "ctk4_equal40",
    "ctk6_equal40",
    "ctk6_equal100",
    "ctk36_equal40",
    "ct_fewlarge",
    "ct+_fewlarge",
    "ct+_giant0.3",
    "iid_w10_equal100",
    "re_w10_equal100",
    "iid_attc_giant0.3",
    "ltmle_iid_giant0.5",
    "ltmle_re_giant0.5",
)
G2_PSU: Final[str] = "jk1_iid_psu_giant0.5"
G3_CELLS: Final[tuple[str, ...]] = (
    "iid_giant0.1",
    "iid_giant0.3",
    "re_giant0.3",
    "re+_giant0.3",
    "iid_fewlarge",
    "re_fewlarge",
    "re+_fewlarge",
    "iid_tenlarge",
    "re_tenlarge",
    "iid_slack10",
    "ctk20_equal40",
    "iid_floor9",
    "iid_floor10",
    "ltmle_iid_ltmle5",
    "ltmle_re+_ltmle5",
    "iid_mix6",
)
G3_SHARE_CELLS: Final[tuple[str, ...]] = (
    "iid_pois20_J100",
    "iid_geom_J50",
    "re_geom_J50",
    "jk1_iid_lnorm1_J60",
)
#: The JK1 calibration cell: F1 adds only the ``concentrated_psu_plugin`` status to the JK1 path
#: (plan section 6), so it gates on its label (G3 share) and its readings are reported under
#: :data:`JK1_OWNER`, the owner of the JK1 replicate variance.
JK1_CELL: Final[str] = "jk1_iid_lnorm1_J60"
JK1_OWNER: Final[str] = "X151-F2"
#: The readings that can read red on the conservative side (D2's SE ratio above 1, a predictive
#: pass below 0.90 at :data:`LIMIT_SCALE` times ``R``): a test of whether V3 is more than 7%
#: conservative at few effective clusters. Their declared route: a red only through
#: ``lo > 1.07``, with the coverage floor met, is published as "conservative by up to X%" under
#: :data:`AT_RISK_OWNER` and does not fail G1; their coverage and anti-conservative clauses gate.
AT_RISK: Final[frozenset[str]] = frozenset(
    {
        "iid_lnorm1_J30/ey1",
        "iid_lnorm1_J30/ate",
        "iid_lnorm1_J30/ey0",
        "cv_fewlarge/ate",
        "ltmle_re_lnorm1_J30/ate_regimen[always vs never]",
        "ltmle_re_lnorm1_J30/ey_regimen[never]",
        "iid_fewlarge/ate",
        "re_fewlarge/ate",
        "iid_giant0.3/ate",
    }
)
AT_RISK_OWNER: Final[str] = "X151-F6"
#: The pooled safety reading (plan 4a, (D-d)): the supported replicates of D2's
#: ``d2_pool`` readings, read as one safety reading; a red fails G1 and is diagnosed under
#: :data:`POOL_OWNER`.
POOL: Final[str] = "pool:iid_geom_J20+iid_lnorm1_J20/ey1+ey0"
POOL_OWNER: Final[str] = "X151-F1"
#: The family forecast's limit column: ``R`` times this.
LIMIT_SCALE: Final[float] = 20.0
#: The declaration's point-family bar (:func:`point_family`) and per-reading sizing target.
POINT_FAMILY: Final[float] = 0.95
POINT_READING: Final[float] = 0.99

#: Registered ``R`` by cell (plan 4a); every other cell runs at :data:`R_CALIBRATION`.
R_CALIBRATION: Final[int] = 4000
R_WITHHELD: Final[int] = 1000
R_RAISED: Final[dict[str, int]] = dict.fromkeys((*G2_CELLS, G2_PSU), R_WITHHELD) | {
    "re+_fewlarge": 12000,
    "ltmle_re+_ltmle5": 24000,
    "ctk4_equal40": 2000,
    "iid_geom_J20": 4400,
    "iid_lnorm1_J20": 5600,
    "iid_lnorm1_J30": 8000,
    "iid_lnorm1_J50": 4400,
    "iid_lnorm1.5_J50": 5600,
    "re_lnorm1_J30": 8000,
    "ct_geom_J50": 4400,
    "iid_invN_lnorm1.5_J50": 5200,
    "ltmle_iid_lnorm1_J30": 4400,
    "ltmle_re_lnorm1_J30": 4400,
    "jk1_iid_lnorm1_J60": 4400,
    "iid_pois20_J100": 8000,
    "ltmle_iid_giant0.5": 2000,
}

#: The library label codes a replicate stores.
SUPPORTED, PLUGIN, WITHHELD, BOUNDARY, PSU, OTHER = 2, 1, 0, 3, 4, 5
STATUS: Final[dict[str, int]] = {
    "influence_curve": SUPPORTED,
    "few_cluster_plugin": PLUGIN,
    "few_cluster_estimand_plugin": PLUGIN,
    "no_cluster_variance_plugin": WITHHELD,
    "concentrated_psu_plugin": PSU,
}
#: Per replicate and estimand, besides the rule's
#: :data:`~tests.studies.cluster_mass_concentration_rule.COLUMNS`.
SCALARS: Final[tuple[str, ...]] = (
    "psi",
    "truth",
    "lib_var",
    "lib_se",
    "lib_lo",
    "lib_hi",
    "lib_df",
    "lib_label",
    "lib_count",
    "floor",
)
FIELDS: Final[tuple[str, ...]] = SCALARS + rule.COLUMNS


@dataclass(frozen=True)
class Cell:
    """One registered cell.

    Parameters
    ----------
    name : str
        D2's cell name.
    kind : str
        ``point``, ``ltmle`` or ``jk1``.
    law : str
        The law of :mod:`tests.studies.cluster_mass_concentration_laws`.
    design : str
        The size design.
    estimands : tuple of str
        The estimands one fit reports.
    R : int
        Registered replicates.
    weights : str or None
        ``w10``, ``invN`` or none.
    """

    name: str
    kind: str
    law: str
    design: str
    estimands: tuple[str, ...]
    R: int
    weights: str | None = None

    @property
    def random_size(self) -> bool:
        """Whether the cluster sizes are drawn per replicate."""
        return self.design in RANDOM_DESIGNS

    def as_law(self) -> dict[str, Any]:
        """The plain dict the laws module reads."""
        return {
            "name": self.name,
            "kind": self.kind,
            "law": self.law,
            "design": self.design,
            "estimands": list(self.estimands),
            "weights": self.weights,
        }


def _cells() -> tuple[Cell, ...]:
    fixed: tuple[str, ...] = (
        "giant0.1",
        "giant0.3",
        "giant0.5",
        "giant0.7",
        "giant0.9",
        "fewlarge",
        "tenlarge",
    )
    fixed += ("equal100", "equal201", "slack10", "floor9", "floor10")
    random: tuple[str, ...] = (
        "geom_J20",
        "geom_J50",
        "lnorm1_J20",
        "lnorm1_J30",
        "lnorm1_J50",
        "lnorm1.5_J50",
    )
    random += ("pois20_J100", "unif2_18_J10")
    spec: list[tuple[str, str, str, tuple[str, ...], str | None, str | None]] = []
    spec += [("point", "iid", d, POINT, None, None) for d in fixed + random]
    spec += [("point", "mix6", "equal100", ATT, "iid_mix6", None)]
    spec += [("point", "mix30", "equal100", ATT, "iid_mix30", None)]
    re_designs = ("giant0.3", "giant0.5", "fewlarge", "tenlarge", "equal100", "lnorm1_J30")
    spec += [("point", "re", d, POINT, None, None) for d in (*re_designs, "geom_J50")]
    spec += [("point", "re+", d, POINT, None, None) for d in ("fewlarge", "giant0.3", "equal100")]
    ct = ("equal100", "equal40", "fewlarge", "lnorm1_J30", "geom_J50")
    spec += [("point", "ct", d, ATT, None, None) for d in ct]
    spec += [("point", "ct+", d, ATT, None, None) for d in ("fewlarge", "giant0.3", "lnorm1_J30")]
    spec += [("point", "cv", d, POINT, None, None) for d in ("equal100", "fewlarge")]
    spec += [("point", "cvp", "equal12x15", POINT, None, None)]
    for k, d in ((4, "equal40"), (6, "equal40"), (20, "equal40"), (6, "equal100")):
        spec += [("point", f"ctk{k}", d, ATT, None, None)]
    spec += [("point", "ctk36", "equal40", ATT, None, None)]
    spec += [("point", "ctk12", "equal40", ATT, None, None)]
    spec += [("point", "iid", "equal100", POINT, "iid_w10_equal100", "w10")]
    spec += [("point", "iid", "lnorm1.5_J50", POINT, "iid_invN_lnorm1.5_J50", "invN")]
    spec += [("point", "re", "equal100", POINT, "re_w10_equal100", "w10")]
    spec += [("point", "attc", "giant0.3", ATT, "iid_attc_giant0.3", None)]
    for law, d in (("iid", "giant0.5"), ("re", "giant0.5"), ("iid", "lnorm1_J30")):
        spec += [("ltmle", f"ltmle_{law}", d, LTMLE, None, None)]
    for law, d in (("re", "lnorm1_J30"), ("iid", "ltmle5"), ("re+", "ltmle5")):
        spec += [("ltmle", f"ltmle_{law}", d, LTMLE, None, None)]
    spec += [("jk1", "jk1_iid", d, POINT, None, None) for d in ("psu_giant0.5", "lnorm1_J60")]
    out = []
    for kind, law, design, estimands, name, weights in spec:
        cell_name = name or f"{law}_{design}"
        R = R_RAISED.get(cell_name, R_CALIBRATION)
        out.append(Cell(cell_name, kind, law, design, estimands, R, weights))
    return tuple(out)


CELLS: Final[tuple[Cell, ...]] = _cells()
BY_NAME: Final[dict[str, Cell]] = {cell.name: cell for cell in CELLS}


# ------------------------------------------------------------------------------- declaration
@cache
def inputs() -> dict[str, Any]:
    """D2's truths and readings (:data:`INPUTS`)."""
    with INPUTS.open() as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def d2_reading(cell: str, est: str) -> dict[str, Any]:
    """D2's lead reading of one (cell, estimand); a missing one is refused."""
    key = f"{cell}/{est}"
    found = inputs()["d2_readings"].get(key)
    if found is None:
        raise DataError(f"{INPUTS.name} records no D2 reading of {key}")
    return dict(found)


def owner(cell: str, est: str) -> str:
    """``gate``, or the row the reading is reported under."""
    if est == "att":
        return "X151-F4"
    if cell in MIX_CELLS:
        return "X151-F5"
    if cell == JK1_CELL:
        return JK1_OWNER
    return "gate"


@cache
def pooled() -> frozenset[str]:
    """The readings the pooled safety reading :data:`POOL` reads."""
    return frozenset(inputs()["d2_pool"]["readings"])


def reading_type(cell: str, est: str) -> str:
    """``all``, ``supported``, ``safety`` or ``label``, from D2's supported share."""
    share = float(d2_reading(cell, est)["share"])
    if share <= 0:
        return "label"
    if share < 0.5:
        return "safety"
    if share >= 0.95 and not BY_NAME[cell].random_size:
        return "all"
    return "supported"


def dc_owner(cell: str) -> str:
    """The owner of a (D-c) reading of ``cell``."""
    return "X151-F3" if cell in F3_CELLS else "X151-F6"


def seed_sequence(cell: str, rep: int) -> np.random.SeedSequence:
    """Replicate ``rep`` of ``cell``'s seed sequence."""
    return np.random.SeedSequence([zlib.crc32((SEED_PREFIX + cell).encode()), rep])


def replicate_seeds(
    cell: str, rep: int
) -> tuple[np.random.SeedSequence, np.random.SeedSequence, np.random.SeedSequence]:
    """The three children of replicate ``rep``'s sequence: the draw, the LTMLE law, the folds.

    The draw's generator, the LTMLE law's integer seed and the point fit's fold seed
    (``random_state``) come from separate children (:meth:`numpy.random.SeedSequence.spawn`), so
    no integer seed repeats a generator's state and no two cells share fold assignments.
    """
    rng_ss, law_ss, fold_ss = seed_sequence(cell, rep).spawn(3)
    return rng_ss, law_ss, fold_ss


def boot_seed(cell: str, est: str) -> int:
    """The bootstrap seed of one reading."""
    return zlib.crc32(f"{BOOT_PREFIX}|{cell}|{est}".encode())


# ------------------------------------------------------------------------------ one replicate
def library_row(e: Any) -> dict[str, float]:
    """The library's label, variance, interval and count of one estimate."""
    from cleverly.exceptions import CapabilityError

    code = STATUS.get(str(e.inference), OTHER)
    count = e.effective_clusters if e.effective_clusters is not None else e.n_clusters
    row = {"psi": float(e.psi), "lib_count": float(count) if count is not None else math.nan}
    try:
        se = float(e.std_error)
    except CapabilityError:
        nan = math.nan
        label = WITHHELD if code == WITHHELD else BOUNDARY
        missing = dict.fromkeys(("lib_var", "lib_se", "lib_lo", "lib_hi", "lib_df"), nan)
        return row | missing | {"lib_label": float(label)}
    replicate = getattr(e, "replicate", None)
    df = replicate.df if replicate is not None else e.reference_df
    return row | {
        "lib_var": float(e.variance),
        "lib_se": se,
        "lib_lo": float(e.ci[0]),
        "lib_hi": float(e.ci[1]),
        "lib_df": float(df) if df is not None else math.inf,
        "lib_label": float(code),
    }


def point_inputs(
    cell: Cell, result: Any, d: Any, cl: np.ndarray, w: np.ndarray
) -> dict[str, dict[str, Any]]:
    """The rule's inputs per estimand of a point fit (D2's ``point_inputs``)."""
    A = d["A"].to_numpy().astype(bool)
    out = {}
    for name in cell.estimands:
        centring = w * A if name == "att" else w
        ic = np.asarray(result.influence_curves[name], float)
        out[name] = {"ic": ic, "cl": cl, "w": w, "centring": centring, "arms": [A, ~A]}
        out[name]["tests"] = [A]
    return out


def ltmle_inputs(cell: Cell, result: Any, frame: Any, ids: np.ndarray) -> dict[str, dict[str, Any]]:
    """The rule's inputs per estimand of an LTMLE fit: each regimen's follow indicators."""
    a1, a2, c1 = (frame[c].to_numpy() for c in ("A1", "A2", "C1"))
    follow = {}
    for label, value in (("always", 1.0), ("never", 0.0)):
        first = a1 == value
        follow[label] = [first, first & (c1 == 1.0) & (a2 == value)]
    w = np.ones(ids.size)
    out = {}
    for name in cell.estimands:
        regimens = ("always", "never") if name == CONTRAST else (name[name.index("[") + 1 : -1],)
        arms = [f for regimen in regimens for f in follow[regimen]]
        ic = np.asarray(result.influence_curves[name], float)
        out[name] = {"ic": ic, "cl": ids, "w": w, "centring": w, "arms": arms, "tests": arms}
    return out


def one_rep(cell: Cell, rep: int) -> dict[str, dict[str, float]]:
    """Fit replicate ``rep`` of ``cell``: the library's row and the rule's components."""
    rng_ss, law_ss, fold_ss = replicate_seeds(cell.name, rep)
    rng = np.random.default_rng(rng_ss)
    if cell.kind == "ltmle":
        seed = int(law_ss.generate_state(1, dtype=np.uint32)[0])
        frame, truth, ids = laws.ltmle_draw(cell.as_law(), rng, seed)
        result = laws.fit_ltmle(frame, int(ids.max()) + 1)
        given = ltmle_inputs(cell, result, frame, ids)
    else:
        d, cov, cl, w = laws.point_draw(cell.as_law(), rng)
        fold_seed = int(fold_ss.generate_state(1, dtype=np.uint32)[0])
        result = laws.fit_point(cell.as_law(), d, cov, fold_seed)
        given = point_inputs(cell, result, d, cl, w)
        law = cell.law.removeprefix("jk1_")
        if law not in inputs()["truths"]:
            raise DataError(f"{INPUTS.name} records no truth of the point law {law!r}")
        truth = inputs()["truths"][law]
    rows = {}
    for name, given_one in given.items():
        lib = library_row(result[name])
        floor = float(rule.JK1_FLOOR) if cell.kind == "jk1" else float(FLOORS[name])
        estimand_floor = result[name].estimand_floor
        if cell.kind != "jk1" and estimand_floor is not None:
            floor = float(estimand_floor)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parts = rule.components(**given_one)
        rows[name] = lib | parts | {"truth": float(truth[name]), "floor": floor}
    return rows


def unit_path(root: Path, cell: str, a: int, b: int) -> Path:
    """The checkpoint file of replicates ``[a, b)`` of ``cell`` under ``root``."""
    return root / cell / f"{a:05d}-{b:05d}.npz"


def run_unit(task: tuple[str, str, int, int, str]) -> tuple[str, int, int, float, int, str]:
    """Fit replicates ``[a, b)`` of a cell and write their checkpoint atomically."""
    root, name, a, b, meta = task
    cell = BY_NAME[name]
    path = unit_path(Path(root), name, a, b)
    if path.exists():
        return name, a, b, 0.0, 0, "skip"
    E = len(cell.estimands)
    arrays = {f: np.full((b - a, E), np.nan) for f in FIELDS}
    cpu = np.zeros(b - a)
    errors = [""] * (b - a)
    start = time.process_time()
    for i, rep in enumerate(range(a, b)):
        t = time.process_time()
        try:
            rows = one_rep(cell, rep)
            for j, est in enumerate(cell.estimands):
                for f in FIELDS:
                    arrays[f][i, j] = rows[est][f]
        except Exception as error:  # a failed fit is a counted replicate, never a crash
            errors[i] = f"{type(error).__name__}: {str(error)[:300]}"
        cpu[i] = time.process_time() - t
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.stem}.tmp{os.getpid()}"
    payload: dict[str, Any] = {
        "reps": np.arange(a, b),
        "errors": np.array(errors),
        "cpu": cpu,
        "meta": np.array(json.dumps({**json.loads(meta), "cell": name})),
    }
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **(payload | arrays))
    os.replace(tmp, path)
    n_err = sum(1 for e in errors if e)
    return name, a, b, time.process_time() - start, n_err, "done"


# ------------------------------------------------------------------------------ units, shards
Unit = tuple[str, int, int]


def units(cells: Iterable[Cell], reps: int | None = None) -> list[Unit]:
    """The units of ``cells``; with ``reps``, each cell's first ``reps`` replicates."""
    out = []
    for cell in cells:
        R = cell.R if reps is None else min(reps, cell.R)
        out += [(cell.name, a, min(R, a + UNIT)) for a in range(0, R, UNIT)]
    return out


def unit_cost(u: Unit) -> float:
    """CPU seconds a unit is expected to take."""
    return (u[2] - u[1]) * COST[BY_NAME[u[0]].kind]


def shard(all_units: Sequence[Unit], i: int, k: int) -> tuple[list[Unit], list[float]]:
    """Shard ``i`` of ``k`` (greedy, longest first, deterministic) and every shard's load."""
    if not 1 <= i <= k:
        raise ValueError(f"shard {i}/{k}")
    load = [0.0] * k
    assign: list[list[Unit]] = [[] for _ in range(k)]
    for u in sorted(all_units, key=lambda u: (-unit_cost(u), u)):
        j = min(range(k), key=lambda j: (load[j], j))
        assign[j].append(u)
        load[j] += unit_cost(u)
    return sorted(assign[i - 1]), load


def _git(*args: str) -> str:
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def provenance() -> dict[str, Any]:
    """The run's HEAD, tree state and library versions."""
    import pandas as pd
    import scipy
    import sklearn

    import cleverly

    return {
        "study": STUDY,
        "head": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "cleverly": getattr(cleverly, "__version__", ""),
        "cleverly_path": cleverly.__file__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "seed_prefix": SEED_PREFIX,
    }


def key_of(head: str, smoke: bool) -> str:
    """The checkpoint directory of a run at ``head``."""
    return ("smoke-" if smoke else "") + head[:12]


# ------------------------------------------------------------------------------ the readings
def cp(k: int, n: int) -> tuple[float, float]:
    """Exact (Clopper-Pearson) :data:`CONFIDENCE` interval of ``k`` of ``n``."""
    a = 1 - CONFIDENCE
    lo = beta_quantile(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta_quantile(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def boot_counts(R: int, seed: int) -> np.ndarray:
    """:data:`B` multinomial resample counts over ``R`` replicates."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(R, np.full(R, 1.0 / R), size=B).astype(np.float32)


def ratio_interval(M: np.ndarray, x: Any, mask: np.ndarray, form: str) -> tuple[float, ...]:
    """Point and percentile bootstrap interval of the SE ratio over replicates ``mask``.

    ``form`` ``fixed`` reads ``x = (psi, se)``, ``z`` reads ``x = z``. Values outside ``mask``
    are zero-filled before the resample sums; NaN below two replicates (D2's (D-a)).
    """
    mask = np.asarray(mask, bool)
    if mask.sum() < 2:
        return math.nan, math.nan, math.nan
    s = mask.astype(np.float32)
    n_b = M @ s
    with np.errstate(invalid="ignore", divide="ignore"):
        if form == "fixed":
            psi, se = (np.where(mask, v, 0.0) for v in x)
            sp, sp2, ss2 = M @ (s * psi), M @ (s * psi * psi), M @ (s * se * se)
            rb = np.sqrt(ss2 / n_b) / np.sqrt((sp2 - sp * sp / n_b) / (n_b - 1))
            point = math.sqrt(np.mean(se[mask] ** 2)) / np.std(psi[mask], ddof=1)
        else:
            z = np.where(mask, x, 0.0)
            sz, sz2 = M @ (s * z), M @ (s * z * z)
            rb = 1 / np.sqrt((sz2 - sz * sz / n_b) / (n_b - 1))
            point = 1 / np.std(z[mask], ddof=1)
    a = (1 - CONFIDENCE) / 2
    lo, hi = np.nanquantile(rb, [a, 1 - a])
    return float(point), float(lo), float(hi)


def z_scores(psi: np.ndarray, truth: np.ndarray, se: np.ndarray, df: np.ndarray) -> np.ndarray:
    """The normal quantile of each studentised error under its own ``t(df)`` reference."""
    with np.errstate(invalid="ignore", divide="ignore"):
        u = (psi - truth) / se
        ok = np.isinf(df) | (np.isfinite(df) & (df > 0))
        tt = np.where(np.isinf(df), stats.norm.cdf(u), stats.t.cdf(u, np.where(ok, df, 1.0)))
        tt = np.where(ok, tt, np.nan)
    return np.asarray(stats.norm.ppf(np.clip(tt, 1e-15, 1 - 1e-15)))


def clauses(lo: float, hi: float, clo: float, chi: float) -> dict[str, bool]:
    """Which G1 and G4 clauses fire on one reading's intervals.

    ``narrow``: SE-ratio lower end below the band (or no ratio). ``wide``: lower end above the
    band, or upper end above it with neither the conservative nor the finite-sample-red reading.
    ``floor``: coverage lower end below :data:`COVERAGE_FLOOR`. ``coverage`` (G4): ``floor``, or
    the coverage upper end below :data:`UPPER_END`.
    """
    read = math.isfinite(lo) and math.isfinite(hi)
    narrow = not read or lo < BAND[0]
    wide = read and (lo > BAND[1] or (hi > BAND[1] and lo <= 1 and chi < FINITE_SAMPLE_COVERAGE))
    floor = clo < COVERAGE_FLOOR
    return {"narrow": narrow, "wide": wide, "floor": floor, "coverage": floor or chi < UPPER_END}


def g1_verdict(lo: float, hi: float, clo: float, chi: float) -> str:
    """``calibrated``, ``conservative``, ``finite-sample red`` or ``red``."""
    fired = clauses(lo, hi, clo, chi)
    if fired["narrow"] or fired["wide"] or fired["floor"]:
        return "red"
    if hi <= BAND[1]:
        return "calibrated"
    if lo > 1:
        return "conservative"
    return "finite-sample red"


@dataclass(frozen=True)
class Arrays:
    """One (cell, estimand)'s non-errored replicates.

    Parameters
    ----------
    cell : Cell
        The cell.
    est : str
        The estimand.
    z : dict of str to numpy.ndarray
        :data:`FIELDS` per replicate.
    errors : int
        Errored replicates, left out of ``z``.
    """

    cell: Cell
    est: str
    z: dict[str, np.ndarray]
    errors: int


def read(
    a: Arrays,
    label: np.ndarray,
    hw: np.ndarray,
    se: np.ndarray,
    df: np.ndarray,
    kind: str,
    M: np.ndarray,
    *,
    ident: bool = False,
) -> dict[str, Any]:
    """One reading of ``kind`` (``all``, ``supported``, ``safety``, ``anti``)."""
    psi, truth = a.z["psi"], a.z["truth"]
    sup = label == SUPPORTED
    cov = sup & np.isfinite(hw) & (np.abs(psi - truth) <= hw)
    R, nsup = sup.size, int(sup.sum())
    out: dict[str, Any] = {"R": R, "supported": nsup, "share": nsup / R if R else math.nan}
    out["kind"] = kind
    if kind == "all":
        clo, chi = cp(int(cov.sum()), R)
        x: Any = (psi, se)
        point, lo, hi = ratio_interval(M, x, sup & np.isfinite(se), "fixed")
        out["coverage"] = float(cov.mean())
    else:
        if nsup < 2:
            return out | {"verdict": "under two supported"}
        clo, chi = cp(int(cov[sup].sum()), nsup)
        z = z_scores(psi, truth, se, df)
        point, lo, hi = ratio_interval(M, z, sup & np.isfinite(z), "z")
        out["coverage"] = float(cov[sup].mean())
    fired = clauses(lo, hi, clo, chi)
    out |= {"cov_ci": (clo, chi), "ratio": point, "ratio_ci": (lo, hi), "fired": fired}
    if kind == "safety":
        out["verdict"] = "pass" if chi >= UPPER_END else "FAIL"
    elif kind in ("all", "supported"):
        verdict = g1_verdict(lo, hi, clo, chi)
        conservative = verdict == "red" and lo > BAND[1] and clo >= COVERAGE_FLOOR
        if conservative and ident:
            verdict = f"today's reading, owned by {dc_owner(a.cell.name)} (D-c)"
        elif conservative and f"{a.cell.name}/{a.est}" in AT_RISK:
            verdict = (
                f"conservative by up to {hi - 1:.0%}, reported under {AT_RISK_OWNER} (at risk)"
            )
        out["verdict"] = verdict
    return out


def library_reading(a: Arrays, kind: str, M: np.ndarray) -> dict[str, Any]:
    """The library's reading of ``kind`` of one (cell, estimand)."""
    z = a.z
    label = z["lib_label"].astype(int)
    fin = np.isfinite(z["lib_var"])
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(z["v0"] - z["lib_var"]) / np.abs(z["lib_var"])
    read_mask = label == SUPPORTED if kind != "all" else np.ones(label.size, bool)
    ident = bool(np.all(rel[fin & read_mask] <= SAME_TOL))
    hw = np.maximum(z["psi"] - z["lib_lo"], z["lib_hi"] - z["psi"])
    out = read(a, label, hw, z["lib_se"], z["lib_df"], kind, M, ident=ident)
    return out | {"boundary": int((label == BOUNDARY).sum())}


def mutation_kind(name: str, cell: str, est: str) -> str:
    """The reading type of a mutation at its witness, from D2's mutated share."""
    share = float(inputs()["d2_mutations"][f"{name}|{cell}/{est}"]["share"])
    return "all" if share >= 0.95 else "supported" if share >= 0.5 else "anti"


def mutation_reading(
    a: Arrays, name: str, fn: Callable[[dict[str, Any]], rule.Readout], counted: Sequence[str]
) -> dict[str, Any]:
    """One mutation at its witness: its reading and whether a counted clause fired.

    A boundary replicate (the library withholds its variance) is not supported under the
    mutation, so over all replicates it does not cover. Below a D2 share of 0.5 only the
    anti-conservative clauses are read.
    """
    z = a.z
    d = dict(z) | {"jk1": a.cell.kind == "jk1"}
    label, df, hw = fn(d)
    label = np.where(z["lib_label"].astype(int) == BOUNDARY, WITHHELD, label)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = hw / rule.crit(df)
    kind = mutation_kind(name, a.cell.name, a.est)
    M = boot_counts(label.size, boot_seed(a.cell.name, a.est))
    out = read(a, label, hw, se, df, kind, M)
    if "fired" not in out:
        return out | {"fires": False, "counted": list(counted), "fired_counted": []}
    fired = out["fired"]
    scope = ("coverage", "narrow") if kind == "anti" else ("coverage", "narrow", "wide")
    hit = [c for c in counted if c in scope and fired[c]]
    return out | {"fires": bool(hit), "counted": list(counted), "fired_counted": hit}


# --------------------------------------------------------------------------- power, family
@dataclass(frozen=True)
class Sizes:
    """The sizes a reading's prediction reads from D2's reading and this run's ``R``.

    Parameters
    ----------
    n_cov_d2, hits : int
        D2's coverage denominator and covered count.
    n_cov : int
        This run's coverage denominator.
    scale : float
        The factor from D2's coverage to this run's (the supported share, where a reading over
        all replicates is predicted from D2's supported ones).
    ratio, sd_d2, sd_run : float
        D2's SE ratio, its SD (from its 99% interval) and this run's SD.
    """

    n_cov_d2: int
    hits: int
    n_cov: int
    scale: float
    ratio: float
    sd_d2: float
    sd_run: float


def _sizes(d2: dict[str, Any], R_d2: int, R_run: int, kind: str) -> Sizes:
    share = float(d2["share"])
    n_sup_d2 = max(int(d2["supported"]), 1)
    over_all = R_d2 >= R_CALIBRATION and share >= 0.95
    n_cov_d2 = R_d2 if over_all else n_sup_d2
    n_sup = max(round(R_run * share), 2)
    lo_d2, hi_d2 = d2["ratio_interval"]
    sd_d2 = (hi_d2 - lo_d2) / 2 / Z_CONF
    return Sizes(
        n_cov_d2=n_cov_d2,
        hits=round(float(d2["coverage"]) * n_cov_d2),
        n_cov=R_run if kind == "all" else n_sup,
        scale=1.0 if kind != "all" or over_all else share,
        ratio=float(d2["ratio"]),
        sd_d2=sd_d2,
        sd_run=sd_d2 * math.sqrt(n_sup_d2 / n_sup),
    )


def _cp_bounds(k: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    a = 1 - CONFIDENCE
    clo = np.where(k > 0, beta_quantile(a / 2, k, n - k + 1), 0.0)
    chi = np.where(k < n, beta_quantile(1 - a / 2, k + 1, n - k), 1.0)
    return clo, chi


def _simulate(
    d2: dict[str, Any], R_d2: int, R_run: int, kind: str, rng: np.random.Generator
) -> tuple[np.ndarray, ...]:
    """Draws of ``(lo, hi, clo, chi)`` of a reading at ``R_run`` from D2's reading at ``R_d2``.

    The posterior predictive. Coverage: a Jeffreys posterior on D2's hits, then a binomial draw at
    this run's size and the exact interval. SE ratio: a true ratio from the normal with D2's point
    and the SD its 99% interval implies, then this run's point, whose SD scales by the square root
    of the sizes.
    """
    z = _sizes(d2, R_d2, R_run, kind)
    p = rng.beta(z.hits + 0.5, z.n_cov_d2 - z.hits + 0.5, POWER_DRAWS) * z.scale
    clo, chi = _cp_bounds(rng.binomial(z.n_cov, p), z.n_cov)
    true = rng.normal(z.ratio, z.sd_d2, POWER_DRAWS)
    est = rng.normal(true, z.sd_run)
    return est - Z_CONF * z.sd_run, est + Z_CONF * z.sd_run, clo, chi


def _point_pass(
    d2: dict[str, Any], R_d2: int, R_run: int, kind: str, *, conservative: bool
) -> float:
    """A reading's exact pass probability at ``R_run`` with the truth at D2's point.

    The coverage is D2's observed share and the true SE ratio D2's point: only this run's noise
    remains, which ``R`` controls. ``conservative`` reads the clause ``lo > 1.07``.
    """
    z = _sizes(d2, R_d2, R_run, kind)
    k = np.arange(z.n_cov + 1)
    pmf = stats.binom.pmf(k, z.n_cov, z.hits / z.n_cov_d2 * z.scale)
    clo, chi = _cp_bounds(k, z.n_cov)
    if kind == "safety":
        return float(np.sum(pmf[chi >= UPPER_END]))
    half = Z_CONF * z.sd_run
    law = stats.norm(z.ratio, z.sd_run)
    top = BAND[1] + half if conservative else math.inf
    inside = law.cdf(top) - law.cdf(BAND[0] + half)
    # the too-wide finite-sample clause: hi > 1.07 and lo <= 1, read where chi < 0.95
    a, b = max(BAND[1] - half, BAND[0] + half), min(1 + half, top)
    wide = max(law.cdf(b) - law.cdf(a), 0.0) if b > a else 0.0
    ratio_ok = np.where(chi < FINITE_SAMPLE_COVERAGE, inside - wide, inside)
    return float(np.sum(pmf * (clo >= COVERAGE_FLOOR) * ratio_ok))


def _fires(lo: Any, hi: Any, clo: Any, chi: Any, counted: Sequence[str], kind: str) -> Any:
    narrow = lo < BAND[0]
    wide = (lo > BAND[1]) | ((hi > BAND[1]) & (lo <= 1) & (chi < FINITE_SAMPLE_COVERAGE))
    coverage = (clo < COVERAGE_FLOOR) | (chi < UPPER_END)
    by = {"narrow": narrow, "wide": wide, "coverage": coverage}
    scope = ("coverage", "narrow") if kind == "anti" else ("coverage", "narrow", "wide")
    out = np.zeros(np.shape(lo), bool)
    for c in counted:
        if c in scope:
            out |= by[c]
    return out


def power(name: str, R: int | None = None) -> dict[tuple[str, str], float]:
    """Each witness's probability that the mutation ``name`` fires at ``R`` (its cell's ``R``)."""
    rng = np.random.default_rng([POWER_SEED, zlib.crc32(name.encode())])
    for mname, _fn, witnesses, counted in rule.MUTATIONS:
        if mname != name:
            continue
        out = {}
        for cell, est in witnesses:
            d2 = inputs()["d2_mutations"][f"{name}|{cell}/{est}"]
            kind = mutation_kind(name, cell, est)
            R_d2 = int(d2_reading(cell, est)["R"])
            lo, hi, clo, chi = _simulate(d2, R_d2, R or BY_NAME[cell].R, kind, rng)
            out[(cell, est)] = float(np.mean(_fires(lo, hi, clo, chi, counted, kind)))
        return out
    raise KeyError(name)


def mutation_power(name: str) -> float:
    """A mutation's power: the probability that some witness fires (independent witnesses)."""
    miss = 1.0
    for p in power(name).values():
        miss *= 1 - p
    return 1 - miss


def dc_eligible(cell: Cell, est: str) -> bool:
    """Whether the library variance is the pre-fix one: equal masses, or a floor cell (D2: 1e-15)."""
    if cell.name in F3_CELLS:
        return True
    return cell.design.startswith("equal") and cell.weights is None and est != "att"


def pass_probability(
    cell: Cell, est: str, R: int | None = None, *, at_point: bool = False, routed: bool = False
) -> float:
    """A gating reading's probability of not reading red at ``R`` (its cell's ``R``).

    The posterior predictive from D2's reading (:func:`_simulate`), or with ``at_point`` the
    probability with the truth at D2's point (:func:`_point_pass`). (D-c) readings never read
    red on ``lo > 1.07``; with ``routed``, nor do the :data:`AT_RISK` readings (their declared
    route, the probability that G1 passes rather than that the reading is not red).
    """
    d2 = d2_reading(cell.name, est)
    kind = reading_type(cell.name, est)
    R_run = R or cell.R
    conservative = not dc_eligible(cell, est) and not (routed and f"{cell.name}/{est}" in AT_RISK)
    if at_point:
        return _point_pass(d2, int(d2["R"]), R_run, kind, conservative=conservative)
    rng = np.random.default_rng([POWER_SEED, zlib.crc32(f"{cell.name}/{est}".encode())])
    lo, hi, clo, chi = _simulate(d2, int(d2["R"]), R_run, kind, rng)
    if kind == "safety":
        return float(np.mean(chi >= UPPER_END))
    narrow = lo < BAND[0]
    wide = (hi > BAND[1]) & (lo <= 1) & (chi < FINITE_SAMPLE_COVERAGE)
    if conservative:
        wide = wide | (lo > BAND[1])
    floor = clo < COVERAGE_FLOOR
    return float(np.mean(~(narrow | wide | floor)))


def pool_supported(scale: float = 1.0) -> int:
    """The pooled safety reading's expected supported replicates at ``R`` times ``scale``."""
    n = 0
    for key in inputs()["d2_pool"]["readings"]:
        cell, est = key.split("/")
        share = float(d2_reading(cell, est)["share"])
        n += round(_scaled_R(BY_NAME[cell], scale) * share)
    return n


def pool_pass_probability(scale: float = 1.0, *, at_point: bool = False) -> float:
    """The pooled safety reading's probability that its coverage upper end reaches 0.935.

    From D2's pool (:data:`INPUTS` ``d2_pool``): a Jeffreys posterior on its covered count, or its
    observed share with ``at_point``, then a binomial at :func:`pool_supported`.
    """
    d2 = inputs()["d2_pool"]
    n_d2, hits = int(d2["supported"]), int(d2["covered"])
    n = pool_supported(scale)
    if at_point:
        k = np.arange(n + 1)
        _clo, chi = _cp_bounds(k, n)
        return float(np.sum(stats.binom.pmf(k, n, hits / n_d2)[chi >= UPPER_END]))
    rng = np.random.default_rng([POWER_SEED, zlib.crc32(POOL.encode())])
    p = rng.beta(hits + 0.5, n_d2 - hits + 0.5, POWER_DRAWS)
    _clo, chi = _cp_bounds(rng.binomial(n, p), n)
    return float(np.mean(chi >= UPPER_END))


def gating_readings() -> list[tuple[Cell, str, str]]:
    """Every (cell, estimand, type) that gates under G1 on its own (the pool's members do not)."""
    out = []
    for cell in CELLS:
        for est in cell.estimands:
            kind = reading_type(cell.name, est)
            if f"{cell.name}/{est}" in pooled():
                continue
            if owner(cell.name, est) == "gate" and kind in ("all", "supported", "safety"):
                out.append((cell, est, kind))
    return out


def _scaled_R(cell: Cell, scale: float) -> int:
    return max(400, round(cell.R * scale / 400) * 400)


@dataclass(frozen=True)
class Forecast:
    """One gating reading's pass probabilities.

    Parameters
    ----------
    predictive : float
        Not red at ``R``, posterior predictive from D2 (D2's uncertainty and this run's noise).
    point : float
        Not red at ``R`` with the truth at D2's point (this run's noise only; what ``R`` sizes).
    limit : float
        Not red at ``LIMIT_SCALE`` times ``R``, predictive: the part ``R`` cannot change.
    """

    predictive: float
    point: float
    limit: float


def forecasts(*, limit: bool = True) -> dict[str, Forecast]:
    """Every gating reading's :class:`Forecast`, the pool (:data:`POOL`) last.

    Without ``limit`` the limit column is NaN (it is the slow one).
    """
    out = {}
    for cell, est, _kind in gating_readings():
        out[f"{cell.name}/{est}"] = Forecast(
            pass_probability(cell, est),
            pass_probability(cell, est, at_point=True),
            pass_probability(cell, est, _scaled_R(cell, LIMIT_SCALE)) if limit else math.nan,
        )
    out[POOL] = Forecast(
        pool_pass_probability(),
        pool_pass_probability(at_point=True),
        pool_pass_probability(LIMIT_SCALE) if limit else math.nan,
    )
    return out


def point_family(each: dict[str, Forecast] | None = None) -> float:
    """The product of the point probabilities over the gating readings outside :data:`AT_RISK`.

    The declaration's sizing gate: at least :data:`POINT_FAMILY`. An :data:`AT_RISK` reading is
    truth-limited (its pass probability falls as ``R`` rises), so ``R`` is not sized on it.
    """
    if each is None:
        each = {
            f"{cell.name}/{est}": Forecast(math.nan, pass_probability(cell, est, at_point=True), 0)
            for cell, est, _kind in gating_readings()
        }
        each[POOL] = Forecast(math.nan, pool_pass_probability(at_point=True), math.nan)
    return float(np.prod([f.point for key, f in each.items() if key not in AT_RISK]))


def family(each: dict[str, Forecast] | None = None) -> float:
    """The expected-red forecast: the predictive probability that no gating reading reads red.

    Independent readings, every clause read (an :data:`AT_RISK` reading's conservative red counts
    as red here, though its declared route does not fail G1). Declared and published, not gated.
    """
    each = forecasts(limit=False) if each is None else each
    return float(np.prod([f.predictive for f in each.values()]))


# ------------------------------------------------------------------------------- summarize
def load(out: Path, head: str | None, allow_partial: bool, smoke: bool) -> tuple[str, dict]:
    """Every cell's arrays from one HEAD's checkpoints; refuses mixed or incomplete data."""
    prefix = "smoke-" if smoke else ""
    keys = sorted(p.name for p in out.iterdir() if p.is_dir() and p.name.startswith(prefix))
    keys = [k for k in keys if smoke or not k.startswith("smoke-")]
    if head is not None:
        keys = [k for k in keys if k == key_of(head, smoke)]
    if len(keys) != 1:
        raise DataError(f"{out}: checkpoints from {len(keys)} HEADs ({keys}); pass --head")
    root = out / keys[0]
    data: dict[str, dict[str, Any]] = {}
    heads = set()
    for cell in CELLS:
        files = sorted((root / cell.name).glob("*.npz"))
        if not files:
            if allow_partial:
                continue
            raise DataError(f"cell {cell.name}: no checkpoints under {root}")
        zs = [np.load(f, allow_pickle=False) for f in files]
        reps = np.concatenate([z["reps"] for z in zs])
        if len(set(reps.tolist())) != len(reps) or (not allow_partial and len(reps) != cell.R):
            raise DataError(f"cell {cell.name}: {len(reps)} replicates, declared {cell.R}")
        for z in zs:
            meta = json.loads(str(z["meta"]))
            heads.add(meta["head"])
            if meta.get("seed_prefix") != SEED_PREFIX:
                raise DataError(f"cell {cell.name}: seed prefix {meta.get('seed_prefix')!r}")
        data[cell.name] = {
            k: np.concatenate([z[k] for z in zs]) for k in zs[0].files if k != "meta"
        }
    if len(heads) > 1:
        raise DataError(f"{root}: units from more than one HEAD: {sorted(heads)}")
    if not data:
        raise DataError(f"{root}: no checkpoints")
    return heads.pop(), data


def arrays(cell: Cell, raw: dict[str, np.ndarray], j: int) -> Arrays:
    """Estimand ``j`` of a cell's loaded data, errored replicates left out."""
    ok = np.array([e == "" for e in raw["errors"]])
    z = {f: raw[f][ok, j] for f in FIELDS}
    return Arrays(cell, cell.estimands[j], z, int((~ok).sum()))


def pool_reading(members: Sequence[Arrays]) -> dict[str, Any]:
    """The pooled safety reading :data:`POOL` over its members' supported replicates.

    It passes when the exact 99% upper end of the pooled supported coverage is at least
    :data:`UPPER_END`; a red fails G1 and goes to diagnosis under :data:`POOL_OWNER`.
    """
    n = k = R = errors = 0
    for a in members:
        z = a.z
        sup = z["lib_label"].astype(int) == SUPPORTED
        hw = np.maximum(z["psi"] - z["lib_lo"], z["lib_hi"] - z["psi"])
        cov = sup & np.isfinite(hw) & (np.abs(z["psi"] - z["truth"]) <= hw)
        n, k, R, errors = n + int(sup.sum()), k + int(cov.sum()), R + sup.size, errors + a.errors
    row: dict[str, Any] = {"cell": POOL.split("/")[0], "est": POOL.split("/")[1], "kind": "safety"}
    row |= {"errors": errors, "R": R, "supported": n, "share": n / R if R else math.nan}
    if n < 2:
        return row | {"verdict": "under two supported", "pass": True}
    clo, chi = cp(k, n)
    ok = chi >= UPPER_END
    verdict = "pass" if ok else f"FAIL, diagnosed under {POOL_OWNER}"
    return row | {"coverage": k / n, "cov_ci": (clo, chi), "verdict": verdict, "pass": ok}


def summarize(data: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Every gate's readings and the verdict."""
    report: dict[str, Any] = {"G0": [], "G1": [], "reported": [], "G2": [], "G3": [], "G4": []}
    report["flagged"] = []
    witnesses = {(c, e) for _n, _f, ws, _c in rule.MUTATIONS for c, e in ws}
    held: dict[tuple[str, str], Arrays] = {}
    pool: list[Arrays] = []
    for cell in CELLS:
        if cell.name not in data:
            continue
        raw = data[cell.name]
        n_err = int(sum(1 for e in raw["errors"] if e))
        if n_err > ERROR_FLAG * len(raw["errors"]):
            report["flagged"].append(f"{cell.name}: {n_err} of {len(raw['errors'])} errored")
        for j, est in enumerate(cell.estimands):
            a = arrays(cell, raw, j)
            if (cell.name, est) in witnesses:
                held[(cell.name, est)] = a
            label = a.z["lib_label"].astype(int)
            R = label.size
            if R < 3:
                continue
            row: dict[str, Any] = {"cell": cell.name, "est": est, "errors": a.errors}
            share = float(np.mean(label == SUPPORTED))
            if cell.name in G0_CELLS:
                d = dict(a.z) | {"jk1": False}
                today_label = rule.today(d)[0]
                keep = label != BOUNDARY
                fin = np.isfinite(a.z["lib_var"])
                rel = np.abs(a.z["v0"][fin] - a.z["lib_var"][fin]) / np.abs(a.z["lib_var"][fin])
                agree = float(np.mean(today_label[keep] == label[keep]))
                ok = agree >= LABEL_SHARE and bool(np.all(rel <= SAME_TOL))
                report["G0"].append(
                    row
                    | {"agree": agree, "max_rel": float(rel.max()), "boundary": int((~keep).sum())}
                    | {"pass": ok}
                )
            if cell.name in G2_CELLS and est != "att":
                report["G2"].append(row | {"supported": share, "pass": share <= 1 - LABEL_SHARE})
            if cell.name == G2_PSU:
                psu = float(np.mean(label == PSU))
                report["G2"].append(row | {"psu": psu, "pass": psu >= LABEL_SHARE})
            if est in ("ate", CONTRAST) and cell.name in G3_CELLS:
                report["G3"].append(row | {"supported": share, "pass": share >= LABEL_SHARE})
            if est == "ate" and cell.name in G3_SHARE_CELLS:
                bar = float(d2_reading(cell.name, est)["share"]) - G3_SLACK
                report["G3"].append(row | {"supported": share, "bar": bar, "pass": share >= bar})
            kind = reading_type(cell.name, est)
            if kind == "label":
                continue
            if f"{cell.name}/{est}" in pooled():
                pool.append(a)
                continue
            M = boot_counts(R, boot_seed(cell.name, est))
            got = row | library_reading(a, kind, M)
            if owner(cell.name, est) != "gate":
                report["reported"].append(got | {"owner": owner(cell.name, est)})
                continue
            verdict = str(got.get("verdict", ""))
            got["pass"] = verdict != "red" and verdict != "FAIL"
            if f"{cell.name}/{est}" in AT_RISK:
                got["at_risk"] = AT_RISK_OWNER
            report["G1"].append(got)
    if pool:
        report["G1"].append(pool_reading(pool))
    for name, fn, ws, counted in rule.MUTATIONS:
        for cell_name, est in ws:
            if (cell_name, est) not in held:
                continue
            got = mutation_reading(held[(cell_name, est)], name, fn, counted)
            report["G4"].append({"mutation": name, "cell": cell_name, "est": est} | got)
    fired: dict[str, bool] = {}
    for g in report["G4"]:
        fired[g["mutation"]] = fired.get(g["mutation"], False) or g["fires"]
    counted_names = [name for name, _f, _w, counted in rule.MUTATIONS if counted]
    report["G4_pass"] = {n: fired.get(n, False) for n in counted_names}
    gates = {g: all(r["pass"] for r in report[g]) for g in ("G0", "G1", "G2", "G3")}
    gates["G4"] = all(report["G4_pass"].values())
    report["gates"] = gates
    report["verdict"] = "pass" if all(gates.values()) else "fail"
    return report


def _fmt(x: Any, p: int = 3) -> str:
    return f"{x:.{p}f}" if isinstance(x, float) and math.isfinite(x) else ""


def print_report(report: dict[str, Any]) -> None:
    """The gate tables and the verdict."""
    for g in ("G0", "G2", "G3"):
        print(f"\n{g}")
        for r in report[g]:
            extra = {k: v for k, v in r.items() if k not in ("cell", "est")}
            print(f"  {r['cell']:24s} {r['est']:30s} {extra}")
    for g in ("G1", "reported", "G4"):
        print(f"\n{g}")
        for r in report[g]:
            cov = r.get("cov_ci", (math.nan, math.nan))
            rat = r.get("ratio_ci", (math.nan, math.nan))
            head = f"{r.get('mutation', '')} " if g == "G4" else ""
            print(
                f"  {head}{r['cell']:24s} {r['est']:30s} {r.get('kind', ''):9s} "
                f"n {r.get('R')} sup {_fmt(r.get('share'))} cov {_fmt(r.get('coverage'))} "
                f"({_fmt(cov[0])}, {_fmt(cov[1])}) ratio {_fmt(r.get('ratio'))} "
                f"({_fmt(rat[0])}, {_fmt(rat[1])}) {r.get('verdict', '')} "
                f"{r.get('owner', '')}{' fires ' + str(r['fired_counted']) if 'fires' in r else ''}"
            )
    print("\nflagged for diagnosis:", report["flagged"] or "none")
    print("G4 fired:", report["G4_pass"])
    print("gates:", report["gates"], "verdict:", report["verdict"])


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, float | np.floating):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer | np.bool_):
        return x.item()
    return x


# ------------------------------------------------------------------------------------- CLI
def select(names: str | None) -> list[Cell]:
    """The named cells, or every cell."""
    if not names:
        return list(CELLS)
    bad = [n for n in names.split(",") if n not in BY_NAME]
    if bad:
        raise SystemExit(f"unknown cells: {bad}")
    return [BY_NAME[n] for n in names.split(",")]


def print_plan(k: int) -> None:
    """Cells, ``R``, mutation powers, the family probability and the cost per shard."""
    for cell in CELLS:
        kinds = {e: reading_type(cell.name, e) for e in cell.estimands}
        print(f"{cell.name:24s} {cell.kind:5s} R={cell.R:6d} {kinds}")
    fits = sum(c.R for c in CELLS)
    print(f"cells {len(CELLS)}, replicates {fits}")
    for name, _f, _w, counted in rule.MUTATIONS:
        if counted:
            print(f"power {name}: {mutation_power(name):.3f} {power(name)}")
    each = forecasts()
    print(f"gating readings {len(each)} (the pool counted once): predictive, point, limit")
    for key, f in each.items():
        if min(f.predictive, f.point, f.limit) < POINT_READING:
            tag = f" at risk, {AT_RISK_OWNER}" if key in AT_RISK else ""
            tag = f" pool, {POOL_OWNER}" if key == POOL else tag
            print(f"  {key:52s} {f.predictive:.3f} {f.point:.3f} {f.limit:.3f}{tag}")
    print(
        f"point family {point_family(each):.3f} (bar {POINT_FAMILY}); "
        f"expected-red forecast: predictive family {family(each):.3f}"
    )
    for cell in CELLS:
        if cell.name == JK1_CELL:
            got = {e: round(pass_probability(cell, e), 3) for e in cell.estimands}
            print(f"reported under {JK1_OWNER}: {cell.name} predictive {got}")
    U = units(CELLS)
    _mine, load = shard(U, 1, k)
    by_kind = {kind: sum(c.R for c in CELLS if c.kind == kind) for kind in COST}
    print(f"replicates by kind {by_kind}; core-hours {sum(load) / 3600:.2f}")
    for i in range(1, k + 1):
        mine, _ = shard(U, i, k)
        reps = sum(u[2] - u[1] for u in mine)
        print(
            f"shard {i}/{k}: {len(mine)} units, {reps} replicates, {load[i - 1] / 3600:.2f} core-h"
        )


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry: ``run``, ``status``, ``plan``, ``truths`` and ``summarize``."""
    p = argparse.ArgumentParser(prog="python -m tests.studies.cluster_mass_concentration")
    p.add_argument("command", choices=("run", "status", "plan", "truths", "summarize"))
    p.add_argument("--output", type=Path)
    p.add_argument("--shard", default="1/1")
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--cells")
    p.add_argument("--reps", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--head")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--json", type=Path)
    a = p.parse_args(argv)
    if a.command == "plan":
        print_plan(a.shards)
        return
    if a.command == "truths":
        for law, recorded in sorted(inputs()["truths"].items()):
            got = laws.ltmle_offset_truths() if law == "ltmle_re+" else laws.point_truth(law)
            diff = max(abs(got[k] - recorded[k]) for k in recorded)
            print(f"{law:10s} max |recomputed - D2| = {diff:.3g}")
        return
    if a.output is None:
        raise SystemExit("--output is required")
    if a.command == "summarize":
        head, data = load(a.output, a.head, a.allow_partial, a.smoke)
        report = summarize(data) | {"head": head, "partial": a.allow_partial}
        print_report(report)
        if a.json is not None:
            a.json.write_text(json.dumps(_jsonable(report), indent=1) + "\n")
        return
    i, k = map(int, a.shard.split("/"))
    if (a.cells or a.reps is not None) and not a.smoke:
        raise SystemExit("run guard: --cells and --reps are for smoke runs (add --smoke)")
    mine, _load = shard(units(select(a.cells), a.reps), i, k)
    meta = provenance()
    root = a.output / key_of(meta["head"] or "nohead", a.smoke)
    if a.command == "status":
        done = [u for u in mine if unit_path(root, *u).exists()]
        n_done, n_all = sum(u[2] - u[1] for u in done), sum(u[2] - u[1] for u in mine)
        print(
            f"shard {i}/{k} at {root.name}: units {len(done)}/{len(mine)}, replicates {n_done}/{n_all}"
        )
        return
    if not a.smoke and (not meta["head"] or meta["dirty"]):
        raise SystemExit(f"run guard: the tree must be a clean checkout at a commit: {meta}")
    print(f"{time.strftime('%H:%M:%S')} shard {i}/{k}: {len(mine)} units, {meta}", flush=True)
    tasks = [(str(root), *u, json.dumps(meta)) for u in mine]
    tasks.sort(key=lambda t: -unit_cost((t[1], t[2], t[3])))
    if a.jobs == 1:
        results: Iterable[tuple[str, int, int, float, int, str]] = map(run_unit, tasks)
    else:
        import multiprocessing as mp

        pool = mp.get_context("fork").Pool(a.jobs, maxtasksperchild=20)
        results = pool.imap_unordered(run_unit, tasks)
    for n, (name, ua, ub, cpu, n_err, what) in enumerate(results, 1):
        if what == "done":
            print(
                f"{time.strftime('%H:%M:%S')} {n}/{len(tasks)} {name} {ua}-{ub} "
                f"cpu/rep {cpu / (ub - ua):.3f}s errors {n_err}",
                flush=True,
            )
    print(f"{time.strftime('%H:%M:%S')} shard {i}/{k} finished", flush=True)


if __name__ == "__main__":
    main()
