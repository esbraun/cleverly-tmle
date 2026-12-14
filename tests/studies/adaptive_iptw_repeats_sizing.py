r"""The sizing stage of ``adaptive-iptw-repeats``: the calibration family's replication count.

**Status: stage 1 ran.**  Four cloud shards fitted frames 0 to 3,999 into ``tests/canonical/
adaptive_iptw_repeats/sizing-replicates.parquet``, which publishes no row.  :func:`declare`
returned ``R`` = 6,400 at stage 1 (``per_arm_replicates`` 6,400, the pooled twenty-row rule
4,400, duplicate check 0.9936, no diagnosis), and the declaration commit set
:data:`tests.studies.adaptive_iptw_repeats.R_CAL` to it.  Stage 2 did not run.

**Input.**  The twenty repeated calibration cells mirror the gate's twenty single-draw
known-mechanism cells of law PD.  Under H2 the median of five draws moves an SE ratio by well
under 0.01, so the input of cell :math:`j` is its single-draw reading :math:`y_j`, corrected by
the paired repeated-minus-single shift :math:`d_j` where that shift is resolved.

- *Gate frames.*  The first :data:`GATE_PILOT` replicates of the gate's ``pd_known`` scene
  (archived from ``7d33cb3871`` before X151 changed the standard errors).  The design was fixed on
  those 2,000 replicates, so the procedure reads exactly them.
- *Fresh frames.*  Frame ``r`` is ``draw_frame("pd", 2000, stream_seed(STUDY, "pilot",
  "pd_repeats", r))`` with this study's record, so no frame repeats a gate frame or a study
  frame.  On each frame the gate's four single-draw fits (``canonical_adaptive_iptw.FITS``,
  ``pd_arms`` to ``pd_regimes_one_step``) and the four ``pd_repeats`` fits run with one base
  seed, ``stream_seed(STUDY, "pilot_fit", "pd_repeats", r)``.
- *Stages.*  Stage 1 is frames 0 to 3,999.  Stage 2, frames 4,000 to 23,999, runs only when stage
  1 ends with no ``R`` from ``per_arm_replicates`` and no other stop; the procedure then reruns
  on all 24,000 frames.  Stage 2 holds 20,000 frames so that, under every simulated truth, the
  chance of ending with no ``R`` among the runs whose true ratios all lie in [0.95, 1.05] stays
  below 0.05 with Monte Carlo margin (:data:`OPERATING_CHARACTERISTICS`).
- *Readings.*  :math:`y_j` is the SE ratio (mean SE over the SD of the estimates) of single-draw
  cell :math:`j` over the gate frames and the fresh frames together, at pilot size
  :math:`P = 2{,}000 + F`.  :math:`d_j` is the repeated cell's SE ratio minus the single-draw
  cell's on the :math:`F` fresh frames, with a paired bootstrap 99% interval (frames resampled
  jointly, :data:`BOOTSTRAP` resamples).

**The declared rule** (:func:`procedure`), at the end of each stage:

1. *Defect trigger.*  A row whose paired interval lies wholly outside :math:`[-0.01, 0.01]` stops
   the procedure at that stage: no ``R`` is declared, and stage 2 does not run on its account.
2. *Shift only where resolved.*  :math:`z_j = y_j + d_j` where the paired interval excludes 0,
   and :math:`z_j = y_j` elsewhere.
3. *R.*  ``per_arm_replicates`` over the seven distinct cells (:func:`distinct_cells`), each
   represented by its member whose :math:`z_j` lies farthest from 1.  Beside it the 20-row
   ``replicates_from_pilot(z, P)``; the declared ``R`` is the larger of the two that exist.
4. *Duplicate check.*  At the declared ``R`` the check of :func:`duplicate_check` must reach
   0.95.
5. *Stops.*  No ``R`` after stage 1 runs stage 2, unless step 1 fired.  The defect trigger, no
   ``R`` after stage 2, or a check below 0.95 marks the family a suspect: the study is not
   declared, and nobody picks an ``R`` by hand.
6. *Diagnosis triggers*, neither a stop nor a change of ``R``: a row whose interval
   :math:`z_j \pm 2.576\,\sigma_P` excludes 1, and the family when the mean of the twenty
   :math:`z_j` departs from 1 by ``OFF_MEAN`` or more.  Each is diagnosed before the declaration.

Run a stage in shards, each into its own file (a rerun of the same command resumes from the last
finished chunk), then merge the shards into the committed file and declare::

    python -m tests.studies.adaptive_iptw_repeats_sizing --frames 0:1000 --jobs 4 \
        --output tests/canonical/adaptive_iptw_repeats/sizing-shard-1.parquet
    python -m tests.studies.adaptive_iptw_repeats_sizing --merge \
        tests/canonical/adaptive_iptw_repeats/sizing-shard-*.parquet
    python -m tests.studies.adaptive_iptw_repeats_sizing --declare
"""

from __future__ import annotations

import argparse
import os
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.studies import adaptive_iptw_properties as gate_properties
from tests.studies import adaptive_iptw_repeats as study
from tests.studies import canonical_adaptive_iptw as gate
from tests.studies import mtp_study_tools as tools
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
#: The gate replicates the design was fixed on: the procedure reads exactly these.
GATE_PILOT: Final[int] = 2_000
#: The fresh frames of stage 1 and of stage 2.
STAGES: Final[tuple[int, int]] = study.SIZING_STAGES
#: The paired bootstrap's resamples, and those of the gate readings' joint covariance.
BOOTSTRAP: Final[int] = 4_000
#: The Monte Carlo draws of the duplicate check.
DUPLICATE_DRAWS: Final[int] = 10_000
#: Rows whose readings correlate above this are one distinct cell.
DUPLICATE_CORRELATION: Final[float] = 0.98
#: The distinct cells the twenty rows form.
DISTINCT_CELLS: Final[int] = 7
#: The defect trigger's band on the paired shift.
DEFECT_BAND: Final[float] = 0.01
#: The duplicate check's target.
DUPLICATE_TARGET: Final[float] = 0.95
#: The tau grid of the duplicate check: the 80% upper bound under the correlated noise.
TAU_GRID: Final[np.ndarray] = np.arange(0.0, 0.1, 0.0025)

# interval_calibration and simultaneous_coverage from
# tests/canonical/adaptive_iptw/property-replicates.parquet
# at 7d33cb3871, positive roles and replicate < 2000, before X151 changed inference.
GATE_REPLICATES = Path(__file__).with_name("adaptive_iptw_gate_pilot.parquet")
SIZING_REPLICATES = STUDY.artifacts / "sizing-replicates.parquet"
#: The estimate columns of a sizing row; the gate's convergence columns follow them.
ESTIMATE_COLUMNS: Final[tuple[str, ...]] = ("estimate", "std_error", "covered")
SIZING_COLUMNS: Final[tuple[str, ...]] = (
    "frame",
    "fit",
    "cell",
    *ESTIMATE_COLUMNS,
    *gate_properties.CONVERGENCE_COLUMNS,
)

#: The gate's single-draw readers of the twenty cells, in the gate's order.
GATE_READERS: Final[tuple[gate.Reader, ...]] = tuple(
    reader
    for reader in gate.READERS
    if reader.scene == "pd_known" and reader.family == "interval_calibration"
)
#: The gate cell names, the sizing replicates' ``cell`` column.
CELLS: Final[tuple[str, ...]] = tuple(reader.cell for reader in GATE_READERS)
#: Each repeated reader beside the single-draw cell it mirrors.
REPEATED_READERS: Final[dict[str, gate.Reader]] = {
    next(
        single.cell
        for single in GATE_READERS
        if single.fit == study.PD_PAIRS[reader.fit] and single.key == reader.key
    ): reader
    for reader in study.READERS
    if reader.scene == "pd_repeats"
}


def short(cell: str) -> str:
    """A gate cell's name without its ``__correctly_specified`` suffix."""
    return cell.removesuffix("__correctly_specified")


# ----------------------------------------------------------------------------------- readings


def gate_matrices(path: Path = GATE_REPLICATES) -> tuple[np.ndarray, np.ndarray]:
    """The estimates and SEs of the twenty cells on the first :data:`GATE_PILOT` gate replicates.

    Returns two arrays of shape ``(GATE_PILOT, 20)``, the columns in :data:`CELLS` order.
    """
    rows = pd.read_parquet(path)
    rows = rows.loc[
        (rows["property"] == "interval_calibration")
        & rows["cell"].isin(CELLS)
        & (rows["replicate"] < GATE_PILOT)
    ]
    estimates = rows.pivot(index="replicate", columns="cell", values="estimate")
    errors = rows.pivot(index="replicate", columns="cell", values="std_error")
    out = estimates.loc[:, list(CELLS)].to_numpy(), errors.loc[:, list(CELLS)].to_numpy()
    if out[0].shape != (GATE_PILOT, len(CELLS)) or np.isnan(out[0]).any():
        raise ValueError(f"the gate's first {GATE_PILOT} replicates do not fill the twenty cells")
    return out


def se_ratio(estimates: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """Each column's mean SE over the SD of its estimates."""
    return np.asarray(errors.mean(axis=0) / estimates.std(axis=0, ddof=1))


def gate_covariance(estimates: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """The joint bootstrap covariance of the twenty gate readings, replicates resampled jointly."""
    rng = np.random.default_rng(stream_seed(STUDY, "sizing", "gate_covariance"))
    size = estimates.shape[0]
    draws = np.array(
        [
            se_ratio(estimates[index], errors[index])
            for index in (rng.integers(0, size, size) for _ in range(BOOTSTRAP))
        ]
    )
    return np.asarray(np.cov(draws, rowvar=False))


def distinct_cells(covariance: np.ndarray) -> np.ndarray:
    """The distinct cell of each row: rows whose readings correlate above 0.98 are one cell.

    Raises
    ------
    ValueError
        When the rows do not form :data:`DISTINCT_CELLS` cells.
    """
    spread = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(spread, spread)
    parent = list(range(len(spread)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(spread)):
        for j in range(i + 1, len(spread)):
            if correlation[i, j] > DUPLICATE_CORRELATION:
                parent[root(j)] = root(i)
    roots = sorted({root(i) for i in range(len(spread))})
    labels = np.array([roots.index(root(i)) for i in range(len(spread))])
    if len(roots) != DISTINCT_CELLS:
        raise ValueError(f"the twenty rows form {len(roots)} distinct cells, not {DISTINCT_CELLS}")
    return labels


def representatives(z: np.ndarray, labels: np.ndarray) -> list[int]:
    """The row of each distinct cell whose reading lies farthest from 1."""
    return [
        int(max(np.flatnonzero(labels == cell), key=lambda i: abs(z[i] - 1.0)))
        for cell in range(int(labels.max()) + 1)
    ]


def duplicate_check(
    z: np.ndarray, pilot: int, replicates: int, covariance: np.ndarray, labels: np.ndarray
) -> float:
    """The family pass probability at ``replicates`` with the duplicates' correlation kept.

    It keeps the joint covariance of the readings, scaled by ``GATE_PILOT / pilot``, gives each
    distinct cell its own departure with ``tau`` at its 80% upper bound under the correlated
    noise, conditions on each cell's reading, and reads the family at ``replicates``.
    """
    rng = np.random.default_rng(stream_seed(STUDY, "sizing", "duplicate_check"))
    cells = int(labels.max()) + 1
    noise, departure, posterior, future = (
        rng.standard_normal((DUPLICATE_DRAWS, cells)) for _ in range(4)
    )
    rows = representatives(z, labels)
    reading, scaled = z[rows], covariance[np.ix_(rows, rows)] * GATE_PILOT / pilot
    root = np.linalg.cholesky(scaled)
    errors = noise @ root.T
    squares = float(((reading - reading.mean()) ** 2).sum())
    tau = 0.1
    for candidate in TAU_GRID:
        values = errors + candidate * departure
        spread = ((values - values.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        if (spread <= squares).mean() <= 0.2:
            tau = float(candidate)
            break
    prior = np.ones((cells, cells)) + tau**2 * np.eye(cells)
    gain = prior @ np.linalg.inv(prior + scaled)
    mean, variance = gain @ reading, prior - gain @ prior
    values, vectors = np.linalg.eigh((variance + variance.T) / 2)
    shrunk = mean + posterior @ (vectors * np.sqrt(np.clip(values, 0.0, None))).T
    observed = shrunk + np.sqrt(pilot / replicates) * (future @ root.T)
    half = tools.Z * np.sqrt(np.diag(scaled)) * np.sqrt(pilot / replicates)
    inside = ((observed - half) > 1.0 - tools.HALF) & ((observed + half) < 1.0 + tools.HALF)
    return float(inside.all(axis=1).mean())


@dataclass(frozen=True)
class Outcome:
    """The declared rule's reading at the end of one stage.

    Parameters
    ----------
    replicates : int or None
        The declared ``R``, or ``None`` when the rule stops or finds none.
    reason : str
        ``"ok"``, ``"defect trigger"``, ``"per_arm no R"`` or ``"duplicate check"``.
    per_arm, pooled : int or None
        The ``R`` of ``per_arm_replicates`` over the distinct cells and of the 20-row
        ``replicates_from_pilot``.
    check : float or None
        The duplicate check at the declared ``R``.
    diagnosed : tuple of str
        The rows whose 99% interval excludes 1, diagnosed before the declaration.
    family_diagnosed : bool
        Whether the mean reading departs from 1 by ``OFF_MEAN`` or more.
    z : numpy.ndarray
        The readings the rule sized, one per row of :data:`CELLS`.
    per_cell : tuple of float
        ``per_arm_replicates``' pass probability of each distinct cell at the declared ``R``.
    """

    replicates: int | None
    reason: str
    per_arm: int | None
    pooled: int | None
    check: float | None
    diagnosed: tuple[str, ...]
    family_diagnosed: bool
    z: np.ndarray
    per_cell: tuple[float, ...] = ()


def procedure(
    y: np.ndarray,
    d: np.ndarray,
    d_low: np.ndarray,
    d_high: np.ndarray,
    pilot: int,
    covariance: np.ndarray,
    labels: np.ndarray,
) -> Outcome:
    """Steps 1 to 4 and 6 of the declared rule on one stage's readings."""
    if ((d_low > DEFECT_BAND) | (d_high < -DEFECT_BAND)).any():
        return Outcome(None, "defect trigger", None, None, None, (), False, y)
    z = y + np.where((d_low > 0) | (d_high < 0), d, 0.0)
    pooled = tools.replicates_from_pilot(z.tolist(), pilot)["R"]
    per = tools.per_arm_replicates(z[representatives(z, labels)].tolist(), pilot)
    if per["R"] is None:
        return Outcome(None, "per_arm no R", None, pooled, None, (), False, z)
    replicates = max(r for r in (per["R"], pooled) if r is not None)
    check = duplicate_check(z, pilot, replicates, covariance, labels)
    departed = np.abs(z - 1.0) > tools.Z * tools.pilot_sigma(pilot)
    diagnosed = tuple(short(CELLS[i]) for i in np.flatnonzero(departed))
    family = bool(abs(float(z.mean()) - 1.0) >= tools.OFF_MEAN)
    per_cell = tuple(tools.per_arm_pass(z[representatives(z, labels)].tolist(), pilot, replicates))
    if check < DUPLICATE_TARGET:
        return Outcome(None, "duplicate check", per["R"], pooled, check, diagnosed, family, z)
    return Outcome(replicates, "ok", per["R"], pooled, check, diagnosed, family, z, per_cell)


def expected_reds(outcome: Outcome, labels: np.ndarray) -> dict[str, float]:
    """The expected red calibration rows at the declared ``R``, and the chance of at least one.

    ``cells`` sums each distinct cell's red probability; ``rows`` weights each by the rows its
    distinct cell holds.
    """
    red = 1.0 - np.asarray(outcome.per_cell)
    held = np.bincount(labels, minlength=red.size)
    return {
        "cells": float(red.sum()),
        "rows": float((red * held).sum()),
        "at_least_one": float(1.0 - np.prod(1.0 - red)),
    }


# -------------------------------------------------------------------- operating characteristics

#: The paired shift's SD at 400 frames, measured on the smoke frames; it scales as
#: ``sqrt(400 / F)``.
PAIRED_SD_AT_400: Final[float] = 0.0015
#: The ``tau`` of the ``tau80`` truth: the duplicate check's 80% upper bound at the gate readings.
TAU_80: Final[float] = 0.030
#: The truth models of the simulated sizing runs.
TRUTHS: Final[tuple[str, ...]] = ("moment", "tau80", "flat")


@dataclass(frozen=True)
class Gate:
    """The gate readings, their joint covariance and the distinct cells, which the design reads."""

    x: np.ndarray
    covariance: np.ndarray
    labels: np.ndarray

    @classmethod
    def read(cls, path: Path = GATE_REPLICATES) -> Gate:
        estimates, errors = gate_matrices(path)
        covariance = gate_covariance(estimates, errors)
        return cls(se_ratio(estimates, errors), covariance, distinct_cells(covariance))

    def representatives(self) -> list[int]:
        return representatives(self.x, self.labels)

    def gls_q(self, tau: float) -> float:
        """The GLS heterogeneity statistic of the seven distinct readings at ``tau``."""
        rows = self.representatives()
        weight = np.linalg.inv(self.covariance[np.ix_(rows, rows)] + tau**2 * np.eye(len(rows)))
        one = np.ones(len(rows))
        x = self.x[rows]
        mean = one @ weight @ x / (one @ weight @ one)
        return float((x - mean) @ weight @ (x - mean))

    def moment_tau(self) -> float:
        """``tau`` at its moment estimate: the smallest grid value with ``Q(tau)`` at its df."""
        df = DISTINCT_CELLS - 1
        return float(next(t for t in np.arange(0.0, 0.1, 0.0005) if self.gls_q(t) <= df))


def truth_sampler(reading: Gate, model: str, rng: np.random.Generator) -> Any:
    """A sampler of the twenty true single-draw SE ratios given the gate readings.

    ``flat`` draws :math:`N(x, S)`, each cell about its own reading.  ``moment`` and ``tau80``
    draw a flat common mean plus one :math:`N(0, \tau^2)` departure per distinct cell,
    conditioned on the seven readings; rows inside a distinct cell keep their reading offsets.
    """
    values, vectors = np.linalg.eigh(reading.covariance)
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    x, labels = reading.x, reading.labels
    if model == "flat":
        return lambda: x + root @ rng.standard_normal(x.size)
    tau = {"tau80": TAU_80, "moment": reading.moment_tau()}[model]
    rows = np.array(reading.representatives())
    seven = x[rows]
    prior = np.ones((rows.size, rows.size)) + tau**2 * np.eye(rows.size)
    gain = prior @ np.linalg.inv(prior + reading.covariance[np.ix_(rows, rows)])
    mean, variance = gain @ seven, prior - gain @ prior
    w, q = np.linalg.eigh((variance + variance.T) / 2)
    root7 = q * np.sqrt(np.clip(w, 0.0, None))

    def draw() -> np.ndarray:
        rho = mean + root7 @ rng.standard_normal(rows.size)
        error = root @ rng.standard_normal(x.size)
        return np.asarray(x + (rho - seven)[labels] + (error - error[rows[labels]]))

    return draw


#: The simulated sizing runs of each truth, in shards of :data:`OPERATING_SHARD_RUNS`.
OPERATING_RUNS: Final[dict[str, int]] = {"flat": 4_000, "moment": 2_000, "tau80": 2_000}
OPERATING_SHARD_RUNS: Final[int] = 1_000


def operating_seed(model: str, shard: int) -> int:
    """The seed of shard ``shard`` of truth ``model``: shard 0 is the truth's own stream."""
    if shard == 0:
        return stream_seed(STUDY, "sizing", "operating", model)
    return stream_seed(STUDY, "sizing", "operating", model, "shard", shard)


def simulate_runs(
    reading: Gate, model: str, sims: int, seed: int, stages: tuple[int, int] = STAGES
) -> pd.DataFrame:
    """``sims`` simulated sizing runs under truth ``model``, one row each.

    Each run draws the true ratios, then each stage's fresh single-draw readings about them with
    the gate's joint covariance scaled to the stage, and the paired shift's noise at
    :data:`PAIRED_SD_AT_400` scaled to the stage, shared inside each distinct cell.  A row holds
    the declared ``R`` (missing when none), the rule's reason, the fresh frames used, and whether
    every true ratio lies in [0.95, 1.05] (a sizeable run).
    """
    rng = np.random.default_rng(seed)
    draw_truth = truth_sampler(reading, model, rng)
    values, vectors = np.linalg.eigh(reading.covariance)
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    x, labels, cells = reading.x, reading.labels, int(reading.labels.max()) + 1
    out: list[dict[str, Any]] = []
    for _ in range(sims):
        true = draw_truth()
        total_y, total_d, fresh = GATE_PILOT * x, np.zeros(x.size), 0
        outcome = None
        for frames in stages:
            single = true + np.sqrt(GATE_PILOT / frames) * (root @ rng.standard_normal(x.size))
            spread = PAIRED_SD_AT_400 * np.sqrt(400 / frames)
            noise = spread * rng.standard_normal(cells)[labels]
            noise = noise + 0.2 * spread * rng.standard_normal(x.size)
            total_y, total_d, fresh = (
                total_y + frames * single,
                total_d + frames * noise,
                fresh + frames,
            )
            pilot = GATE_PILOT + fresh
            d = total_d / fresh
            half = tools.Z * PAIRED_SD_AT_400 * np.sqrt(400 / fresh)
            outcome = procedure(
                total_y / pilot, d, d - half, d + half, pilot, reading.covariance, labels
            )
            if outcome.reason != "per_arm no R":
                break
        assert outcome is not None
        out.append(
            {
                "R": outcome.replicates,
                "reason": outcome.reason,
                "fresh": fresh,
                "sizeable": bool(np.all(np.abs(true - 1.0) <= 0.05)),
            }
        )
    return pd.DataFrame(out)


def summarize_runs(runs: pd.DataFrame) -> dict[str, float]:
    """P(no R), P(no R | sizeable) with its SE and one-sided 95% upper bound, and the R law."""
    none = runs["R"].isna()
    sizeable = int(runs["sizeable"].sum())
    events = int((none & runs["sizeable"]).sum())
    rate = events / sizeable
    error = float(np.sqrt(rate * (1.0 - rate) / sizeable))
    declared = runs["R"].dropna()
    return {
        "runs": float(len(runs)),
        "no_r": float(none.mean()),
        "no_r_sizeable": rate,
        "no_r_sizeable_se": error,
        "no_r_sizeable_upper": rate + 1.645 * error,
        "sizeable": float(sizeable),
        "events": float(events),
        "second_stage": float((runs["fresh"] > STAGES[0]).mean()),
        "mean_r": float(declared.mean()),
        "q95_r": float(np.percentile(declared, 95)),
        "mean_frames": float(runs["fresh"].mean()),
    }


def operating_characteristics(
    reading: Gate, model: str, *, runs: int | None = None, n_jobs: int = 1
) -> dict[str, float]:
    """:func:`summarize_runs` over the declared shards of truth ``model``.

    ``runs`` defaults to :data:`OPERATING_RUNS`; shard ``k`` runs at :func:`operating_seed`.
    """
    from joblib import Parallel, delayed

    total = OPERATING_RUNS[model] if runs is None else runs
    sizes = [
        min(OPERATING_SHARD_RUNS, total - start) for start in range(0, total, OPERATING_SHARD_RUNS)
    ]
    shards = Parallel(n_jobs=n_jobs)(
        delayed(simulate_runs)(reading, model, size, operating_seed(model, shard))
        for shard, size in enumerate(sizes)
    )
    return summarize_runs(pd.concat(shards, ignore_index=True))


#: :func:`operating_characteristics` at the declared stages and :data:`OPERATING_RUNS`
#: (``python -m tests.studies.adaptive_iptw_repeats_sizing --operating --jobs 4``, about 25
#: minutes on four cores).
OPERATING_CHARACTERISTICS: Final[dict[str, dict[str, float]]] = {
    "flat": {
        "runs": 4000,
        "no_r": 0.175,
        "no_r_sizeable": 0.034516,
        "no_r_sizeable_se": 0.003294,
        "no_r_sizeable_upper": 0.039935,
        "sizeable": 3071,
        "events": 106,
        "second_stage": 0.38075,
        "mean_r": 21975.0,
        "q95_r": 37200.0,
        "mean_frames": 11615.0,
    },
    "moment": {
        "runs": 2000,
        "no_r": 0.0185,
        "no_r_sizeable": 0.007154,
        "no_r_sizeable_se": 0.001905,
        "no_r_sizeable_upper": 0.010288,
        "sizeable": 1957,
        "events": 14,
        "second_stage": 0.0905,
        "mean_r": 15977.6,
        "q95_r": 33200.0,
        "mean_frames": 5810.0,
    },
    "tau80": {
        "runs": 2000,
        "no_r": 0.067,
        "no_r_sizeable": 0.013296,
        "no_r_sizeable_se": 0.002696,
        "no_r_sizeable_upper": 0.017731,
        "sizeable": 1805,
        "events": 24,
        "second_stage": 0.202,
        "mean_r": 19585.4,
        "q95_r": 36000.0,
        "mean_frames": 8040.0,
    },
}
#: The declared criterion: P(no R) below this under the moment truth, and P(no R) among the
#: sizeable runs below it under every truth.
CRITERION: Final[float] = 0.05


# ------------------------------------------------------------------------------------- frames


def frame_seed(frame: int) -> int:
    return stream_seed(STUDY, "pilot", "pd_repeats", frame)


def fit_seed(frame: int) -> int:
    return stream_seed(STUDY, "pilot_fit", "pd_repeats", frame)


def fit_frame(frame: int) -> list[dict[str, Any]]:
    """The gate's four single-draw fits and the four repeated fits on fresh frame ``frame``.

    Both sets fit the same frame with the same base seed.  Each row carries the gate cell it
    reads, with ``fit`` ``"single"`` or ``"repeated"``, and the gate's convergence columns of
    its fit, so the diagnosis can read a fit that did not converge.
    """
    data = gate.draw_frame("pd", study.N_PD, frame_seed(frame))
    truth = gate.truths("pd")
    seed = fit_seed(frame)
    rows: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for repeated, single in study.PD_PAIRS.items():
            fits = {
                "single": gate.FITS[single](data, study.N_PD, seed),
                "repeated": study.FITS[repeated](data, study.N_PD, seed),
            }
            diagnostics = {
                kind: gate_properties.convergence(result) for kind, result in fits.items()
            }
            for reader in (reader for reader in GATE_READERS if reader.fit == single):
                readers = {"single": reader, "repeated": REPEATED_READERS[reader.cell]}
                for kind, result in fits.items():
                    row = gate_properties._estimate_row(
                        readers[kind], result, truth, replicate=frame, n=study.N_PD, requested=1
                    )
                    rows.append(
                        {
                            "frame": frame,
                            "fit": kind,
                            "cell": reader.cell,
                            **{column: row[column] for column in ESTIMATE_COLUMNS},
                            **diagnostics[kind],
                        }
                    )
    return rows


def fit_frames(frames: Sequence[int], n_jobs: int = 1) -> pd.DataFrame:
    """The sizing rows of ``frames``, fitted over ``n_jobs`` processes."""
    from joblib import Parallel, delayed

    batches = Parallel(n_jobs=n_jobs)(delayed(fit_frame)(frame) for frame in frames)
    return pd.DataFrame([row for rows in batches for row in rows], columns=list(SIZING_COLUMNS))


def write_frames(rows: pd.DataFrame, path: Path = SIZING_REPLICATES) -> pd.DataFrame:
    """Merge ``rows`` into the committed sizing replicates; a refitted frame replaces its rows.

    The merged file is written beside ``path``, synced, and renamed over it, so a write that
    stops part way leaves the previous file whole.
    """
    if path.exists():
        kept = pd.read_parquet(path)
        rows = pd.concat([kept.loc[~kept["frame"].isin(rows["frame"])], rows], ignore_index=True)
    rows = rows.sort_values(["frame", "fit", "cell"], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            rows.to_parquet(file, index=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return rows


@dataclass(frozen=True)
class Readings:
    """One stage's readings: ``y``, ``d`` and its paired 99% interval, at pilot ``pilot``."""

    y: np.ndarray
    d: np.ndarray
    d_low: np.ndarray
    d_high: np.ndarray
    pilot: int
    fresh: int


def _wide(rows: pd.DataFrame, fit: str, value: str) -> np.ndarray:
    table = rows.loc[rows["fit"] == fit].pivot(index="frame", columns="cell", values=value)
    return table.loc[:, list(CELLS)].to_numpy()


def readings(rows: pd.DataFrame, gate_estimates: np.ndarray, gate_errors: np.ndarray) -> Readings:
    """``y_j`` over the gate frames and the fresh frames, and the paired ``d_j`` on the fresh ones.

    A frame enters only when both fits filled all twenty cells, so the pairing holds.
    """
    complete = rows.dropna(subset=["estimate", "std_error"])
    counts = complete.groupby("frame").size()
    frames = counts.index[counts == 2 * len(CELLS)]
    complete = complete.loc[complete["frame"].isin(frames)]
    single_e, single_s = (
        _wide(complete, "single", "estimate"),
        _wide(complete, "single", "std_error"),
    )
    repeat_e, repeat_s = (
        _wide(complete, "repeated", "estimate"),
        _wide(complete, "repeated", "std_error"),
    )
    y = se_ratio(np.vstack([gate_estimates, single_e]), np.vstack([gate_errors, single_s]))
    d = se_ratio(repeat_e, repeat_s) - se_ratio(single_e, single_s)
    rng = np.random.default_rng(stream_seed(STUDY, "sizing", "paired_bootstrap", len(frames)))
    size = len(frames)
    draws = np.empty((BOOTSTRAP, len(CELLS)))
    for b in range(BOOTSTRAP):
        index = rng.integers(0, size, size)
        draws[b] = se_ratio(repeat_e[index], repeat_s[index]) - se_ratio(
            single_e[index], single_s[index]
        )
    alpha = 1.0 - STUDY.margins.confidence_level
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
    return Readings(y, d, low, high, GATE_PILOT + size, size)


def declare(
    rows: pd.DataFrame | None = None, gate_path: Path = GATE_REPLICATES
) -> tuple[int, Outcome]:
    """The declared rule on the committed sizing replicates: ``(stage, outcome)``.

    Stage 1 reads frames 0 to 3,999.  When it ends with no ``R`` from ``per_arm_replicates``, the
    rule reads all 24,000 frames as stage 2.  While no stage-2 frame exists the outcome is stage
    1's, with the reason ``"per_arm no R"``, the cue to run stage 2.

    Raises
    ------
    ValueError
        When a stage-1 frame is missing, or when stage 1 calls for stage 2 and some but not all
        of its frames are present.
    """
    rows = pd.read_parquet(SIZING_REPLICATES) if rows is None else rows
    gate_estimates, gate_errors = gate_matrices(gate_path)
    covariance = gate_covariance(gate_estimates, gate_errors)
    labels = distinct_cells(covariance)
    present = set(rows["frame"].unique())
    first = range(STAGES[0])
    if not set(first) <= present:
        raise ValueError(f"stage 1 needs frames 0 to {STAGES[0] - 1}")
    stage_1 = readings(rows.loc[rows["frame"] < STAGES[0]], gate_estimates, gate_errors)
    outcome = procedure(
        stage_1.y, stage_1.d, stage_1.d_low, stage_1.d_high, stage_1.pilot, covariance, labels
    )
    total = sum(STAGES)
    if outcome.reason != "per_arm no R":
        return 1, outcome
    second = set(range(STAGES[0], total))
    if not second & present:
        return 1, outcome
    if not second <= present:
        missing = len(second - present)
        raise ValueError(
            f"stage 2 needs frames {STAGES[0]} to {total - 1}; {missing} of them are missing"
        )
    stage_2 = readings(rows.loc[rows["frame"] < total], gate_estimates, gate_errors)
    return 2, procedure(
        stage_2.y, stage_2.d, stage_2.d_low, stage_2.d_high, stage_2.pilot, covariance, labels
    )


def pending_frames(frames: Sequence[int], path: Path) -> list[int]:
    """The frames of ``frames`` that ``path`` does not yet hold, so a stopped shard resumes."""
    if not path.exists():
        return list(frames)
    done = set(pd.read_parquet(path, columns=["frame"])["frame"].unique())
    return [frame for frame in frames if frame not in done]


def fit_shard(
    frames: Sequence[int], path: Path, *, n_jobs: int = 1, chunk: int = 20
) -> pd.DataFrame:
    """Fit the pending ``frames`` in chunks, merging each finished chunk into ``path``.

    A chunk is written before the next one starts, so a shard that stops loses at most one
    chunk, and a rerun of the same command fits only the frames ``path`` lacks.
    """
    pending = pending_frames(frames, path)
    for start in range(0, len(pending), chunk):
        part = pending[start : start + chunk]
        write_frames(fit_frames(part, n_jobs=n_jobs), path)
        print(f"frames {part[0]}..{part[-1]} written to {path}", flush=True)
    return pd.read_parquet(path)


def merge_shards(paths: Sequence[Path], path: Path = SIZING_REPLICATES) -> pd.DataFrame:
    """Merge shard files into the committed sizing replicates.

    Raises
    ------
    ValueError
        When two shards hold the same frame, or a frame lacks one of its forty rows.
    """
    shards = [pd.read_parquet(shard) for shard in paths]
    frames = [set(shard["frame"].unique()) for shard in shards]
    for i, left in enumerate(frames):
        for right in frames[i + 1 :]:
            if left & right:
                raise ValueError(f"two shards hold frames {sorted(left & right)[:5]}")
    rows = pd.concat(shards, ignore_index=True)
    counts = rows.groupby("frame").size()
    if (counts != 2 * len(CELLS)).any():
        raise ValueError(
            f"frames without {2 * len(CELLS)} rows: {list(counts.index[counts != 2 * len(CELLS)])[:5]}"
        )
    return write_frames(rows.loc[:, list(SIZING_COLUMNS)], path)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--frames", help="START:STOP, the fresh frames to fit")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=SIZING_REPLICATES,
        help="the parquet file --frames writes and resumes from (default: the committed file)",
    )
    parser.add_argument("--chunk", type=int, default=20, help="frames per checkpoint")
    parser.add_argument(
        "--merge", type=Path, nargs="+", help="merge shard files into the committed file"
    )
    parser.add_argument("--declare", action="store_true", help="apply the declared rule")
    parser.add_argument(
        "--operating", action="store_true", help="simulate the declared sizing runs per truth"
    )
    args = parser.parse_args(argv)
    if args.operating:
        gate_reading = Gate.read()
        for truth in TRUTHS:
            print(truth, operating_characteristics(gate_reading, truth, n_jobs=args.jobs))
    if args.frames:
        start, stop = (int(part) for part in args.frames.split(":"))
        rows = fit_shard(range(start, stop), args.output, n_jobs=args.jobs, chunk=args.chunk)
        print(f"{rows['frame'].nunique()} frames in {args.output}")
    if args.merge:
        rows = merge_shards(args.merge)
        print(f"{rows['frame'].nunique()} frames merged into {SIZING_REPLICATES}")
    if args.declare:
        stage, outcome = declare()
        print(f"stage {stage}: R {outcome.replicates} ({outcome.reason})")
        print(f"per_arm R {outcome.per_arm}; pooled 20-row R {outcome.pooled}")
        print(f"duplicate check {outcome.check}; diagnose {list(outcome.diagnosed)}")
        print(f"family diagnosed {outcome.family_diagnosed}")


if __name__ == "__main__":
    main()
