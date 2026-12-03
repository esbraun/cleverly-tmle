r"""Pilot P0 of ``inverse-weight-calibration``, on its own seed stream (X132 plan rev 13, section 5.2).

P0 checks that the second law does what it is built to do and fixes the provisional constants
before the declaration: the L1 interaction (P0-a to P0-c, on a ladder), ``sigma_b`` of LC (P0-e,
on a ladder) and the L2 interaction (P0-f); it measures the redraw reference's size on oracle
scores and the large-call fallback's member rate, which sets S1N's form (P0-d), and the rates the
design test recomputes the declared cells' pass probabilities at (P0-g, P0-h). Rev 8's run fixed
the floor at 10 (:data:`~cleverly.validation._weight_calibration.IW_FLOOR`); after the change of
reference only P0-c and P0-d rerun, on the same seeds. Every
key draws from :data:`~tests.studies.inverse_weight_calibration.PILOT_STREAM` (a smoke from
:data:`~tests.studies.inverse_weight_calibration.SMOKE_STREAM`), which no declared group reads,
under a pilot group name, so no pilot sample is a declared one.

=====================  ======  ===================================================================
group                  keys    what it reads
=====================  ======  ===================================================================
``pop-L1-<c>``         1       P0-b: a main-terms logistic fit on 10^6 rows of L1 at rung ``c``;
                               the population slope and ``E[pi0/pibar - 1]`` in the lowest merged
                               group at each floor
``pop-L2``             1       P0-f: the computed power of the ``W1*W2`` row over a grid of ``c``
``iw-L0``, ``iw-L1``   10,000  P0-d: the member statistic alone on the oracle score (L1 at 0.8),
                       each    at floor 10, with the redraw reference at its default ``B``
                               (``m = 4``); the empirical-variance alternative
``iw-L1-large``        10,000  P0-d: ``propensity[1]`` alone on L1's oracle score at
                               ``n = 10^5`` through the chi-square fallback (work cap patched)
``iw-LW``              2,000   the weighted member on the oracle score
``iw-LC-<sigma>``      2,000   P0-e: the clustered member and the member with the cross term
                       each    dropped, on the oracle score, at each ``sigma_b`` rung
``bal-L0``             2,000   P0-h: the redraw bands alone on the oracle score, ``m = 2`` and
                               ``m = 4``; the null-form normal and empirical-variance readings
``bal-LC-<sigma>``     2,000   P0-h: the clustered normal bands alone, ``m = 2`` and ``m = 4``
                       each
``fit-L1-<c>``         500     P0-a to P0-c: L1 main-terms logistic fits at each rung
                       each
``fit-L0-oracle``      1,000   P0-g: L0 oracle fits; the SE ratio of ``W1``; S2's rule rate
``fit-L0-logit``       500     P0-h: L0 logistic fits with the two functions (B2L), F1 and M1
``fit-LH``             300     LH logistic fits (C3, C3b), information
``fit-large``          2,000   P0-h: B2N's three fits at ``n = 10^5`` under the fallback
``fit-L2``             300     P0-f: L2 logistic fits at the population's ``c`` (redraw power)
``fit-estimators``     2       one CTMLE and one DRTMLE fit's reading, information
=====================  ======  ===================================================================

**Running.** ``python -m tests.studies.inverse_weight_calibration_pilot run --output DIR --jobs J
--part population|alone|fits [--shard i/k] [--count K --smoke]``, the parts in that order: the
``fits`` part reads ``pop-L2``'s chunk from ``DIR`` for ``fit-L2``'s ``c`` and refuses without
it. Each group's keys are cut into chunks (:data:`CHUNK`); a finished chunk is written to
``DIR/chunks/`` atomically and a rerun into the same ``DIR`` skips it, so a stopped run resumes
where it stopped. ``merge --output OUT DIR1 ... DIRk`` joins shards' chunks into
``OUT/p0-records.parquet`` and refuses a missing or doubled chunk; ``summary --output OUT``
writes ``OUT/p0-summary.json``, every gate read by code (:func:`summarize`), which the design
test reads once it is committed beside this module as :data:`SUMMARY`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import warnings
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from cleverly.sensitivity import _balance_bands as bands
from cleverly.utils.bounds import resolve_g_bounds
from cleverly.validation import _weight_calibration as iw
from tests.studies import _inverse_weight_laws as laws
from tests.studies import inverse_weight_calibration as study

#: Rows of a population fit (P0-b, P0-f), and of a smoke's.
POPULATION: Final[int] = 1_000_000
SMOKE_POPULATION: Final[int] = 20_000
#: P0-f's grid of the L2 interaction.
L2_GRID: Final[tuple[float, ...]] = tuple(round(0.05 + 0.01 * i, 2) for i in range(56))
#: P0-f's target band of the computed power, and the power the smallest ``c`` must reach.
POWER_BAND: Final[tuple[float, float]] = (0.88, 0.95)
#: The rows of P0-f's family: ``W1``, ``W2``, ``W1*W2``.
L2_FAMILY: Final[int] = 3


@dataclass(frozen=True)
class PilotGroup:
    """One pilot group.

    Parameters
    ----------
    name : str
        The group id, which labels its seeds.
    kind : str
        ``"population"``, ``"iw"`` (member alone), ``"balance"`` (bands alone), ``"fit"``
        (a declared group's design) or ``"estimators"``.
    law : str
        The law.
    keys : int
        Its keys.
    value : float or None
        The tuned constant (a ladder rung), ``None`` for the law's own or one P0 sets.
    design : str or None
        For ``"fit"``, the declared group whose fit and readings it reuses.
    """

    name: str
    kind: str
    law: str
    keys: int
    value: float | None = None
    design: str | None = None


def _groups() -> dict[str, PilotGroup]:
    out = [
        *(PilotGroup(f"pop-L1-{c:g}", "population", "L1", 1, c) for c in laws.L1_LADDER),
        PilotGroup("pop-L2", "population", "L2", 1),
        PilotGroup("iw-L0", "iw", "L0", 10_000, 0.0),
        PilotGroup("iw-L1", "iw", "L1", 10_000, laws.L1_LADDER[0]),
        PilotGroup("iw-L1-large", "iw_large", "L1", 10_000, laws.L1_LADDER[0]),
        PilotGroup("iw-LW", "iw", "LW", 2_000, 0.0),
        *(PilotGroup(f"iw-LC-{s:g}", "iw", "LC", 2_000, s) for s in laws.SIGMA_LADDER),
        PilotGroup("bal-L0", "balance", "L0", 2_000, 0.0),
        *(PilotGroup(f"bal-LC-{s:g}", "balance", "LC", 2_000, s) for s in laws.SIGMA_LADDER),
        *(PilotGroup(f"fit-L1-{c:g}", "fit", "L1", 500, c, "L1_logit") for c in laws.L1_LADDER),
        PilotGroup("fit-L0-oracle", "fit", "L0", 1_000, 0.0, "L0_oracle"),
        PilotGroup("fit-L0-logit", "fit", "L0", 500, 0.0, "L0_logit"),
        PilotGroup("fit-LH", "fit", "LH", 300, 0.0, "LH_logit"),
        PilotGroup("fit-large", "fit", "L0H", 2_000, 0.0, "large"),
        PilotGroup("fit-L2", "fit", "L2", 300, None, "L2_logit"),
        PilotGroup("fit-estimators", "estimators", "L0", 2, 0.0),
    ]
    return {group.name: group for group in out}


GROUPS: Final[Mapping[str, PilotGroup]] = _groups()
PARTS: Final[Mapping[str, tuple[str, ...]]] = {
    "population": tuple(g for g, v in GROUPS.items() if v.kind == "population"),
    "alone": tuple(g for g, v in GROUPS.items() if v.kind in ("iw", "iw_large", "balance")),
    "fits": tuple(g for g, v in GROUPS.items() if v.kind in ("fit", "estimators")),
}
#: Keys per checkpoint chunk, by kind.
CHUNK: Final[Mapping[str, int]] = {
    "population": 1,
    "iw": 500,
    "iw_large": 100,
    "balance": 50,
    "fit": 25,
    "estimators": 1,
}
#: The committed summary, once P0 has run.
SUMMARY: Final[Path] = Path(__file__).with_name("inverse_weight_calibration_p0.json")


# ---- chunks -------------------------------------------------------------------------------------


def chunks(group: str, count: int | None = None) -> list[tuple[str, int, int]]:
    """``(group, first, stop)`` of every chunk of one group, ``count`` keys at most."""
    spec = GROUPS[group]
    total = spec.keys if count is None else min(spec.keys, count)
    size = CHUNK[spec.kind]
    return [(group, first, min(first + size, total)) for first in range(0, total, size)]


def shard_chunks(
    groups: Iterable[str], shard: tuple[int, int] | None, count: int | None = None
) -> list[tuple[str, int, int]]:
    """The chunks of one shard: a contiguous block of every group's chunks."""
    index, total = (1, 1) if shard is None else shard
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    out = []
    for group in groups:
        every = chunks(group, count)
        out += [c for i, c in enumerate(every) if i * total // len(every) == index - 1]
    return out


def chunk_path(directory: Path, chunk: tuple[str, int, int]) -> Path:
    group, first, stop = chunk
    return directory / "chunks" / f"{group}__{first:05d}-{stop:05d}.parquet"


# ---- the population groups ----------------------------------------------------------------------


def _population_fit(frame: pd.DataFrame) -> np.ndarray:
    design = frame[["W1", "W2"]].to_numpy(dtype=float)
    model = laws.MainTermsLogistic().fit(design, frame[laws.TREATMENT].to_numpy())
    return np.asarray(model.predict_proba(design)[:, 1], dtype=float)


def population_l1(value: float, seed: int, size: int = POPULATION) -> dict[str, Any]:
    """P0-b on 10^6 rows of L1: the population fit's slope and lowest-group miscalibration.

    The merge of the fitted score at ``n = 2000`` is reproduced on the population by scaling
    the floor by ``10^6 / 2000``: with unit weights a group's effective expected count is its
    sum of scores, so the scaled floor closes the groups the sample's floor closes in
    expectation.
    """
    frame = laws.draw("L1", size, seed, value)
    pibar = _population_fit(frame)
    pi0 = laws.oracle_score(laws.LAWS["L1"], frame["W1"].to_numpy(), frame["W2"].to_numpy(), value)
    treatment = frame[laws.TREATMENT].to_numpy(dtype=float)
    logit = np.log(pibar / (1.0 - pibar))
    slope = LogisticRegression(C=np.inf, solver="newton-cholesky", max_iter=1000, tol=1e-10)
    slope.fit(logit[:, None], treatment)
    out: dict[str, Any] = {
        "value": value,
        "population_slope": float(slope.coef_[0, 0]),
        "score_min": float(pibar.min()),
        "score_q01": float(np.quantile(pibar, 0.01)),
    }
    for floor in study.FLOORS:
        codes = iw.groups(pibar, np.ones(size), floor * size / laws.N)
        lowest = codes == 0
        out[f"gap_f{floor:g}"] = float(np.mean(pi0[lowest] / pibar[lowest] - 1.0))
        out[f"lowest_share_f{floor:g}"] = float(np.mean(lowest))
        out[f"groups_f{floor:g}"] = int(codes.max() + 1)
    return out


def l2_power(value: float, seed: int, size: int = POPULATION) -> dict[str, float]:
    """P0-f at one ``c``: the computed power of the ``W1*W2`` row at ``n = 2000``.

    On 10^6 rows of L2 (common random numbers across ``c``: the same seed draws the same
    covariates and uniforms), the main-terms logistic limit ``pibar``, clipped at the bound a
    fit of 2000 rows uses. The expected weighted SMD replaces each arm indicator by ``pi0``, the
    plug-in centre by ``pibar`` (the shipped centre's form), the spread by the arms'
    ``pi0``-weighted variances; the null-form SE of the row is the shipped one on the population
    sample, scaled to ``n = 2000``. Power is two-sided at ``z_{1 - 0.05/6}``.
    """
    frame = laws.draw("L2", size, seed, value)
    w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
    pibar = _population_fit(frame)
    pi0 = laws.oracle_score(laws.LAWS["L2"], w1, w2, value)
    lower, upper = resolve_g_bounds("auto", laws.N)
    raw = np.column_stack([1.0 - pibar, pibar])
    clipped = np.clip(raw, lower, upper)
    matrix = np.column_stack([w1, w2, w1 * w2])
    lay = bands.layout(raw, clipped, np.ones(size), matrix, (laws.ATE_CONTRAST,))
    x = lay.matrix[:, 2]

    def mean(weight: np.ndarray) -> float:
        return float(weight @ x / weight.sum())

    one, zero = 1.0 / clipped[:, 1], 1.0 / clipped[:, 0]
    m1, m0 = mean(pi0), mean(1.0 - pi0)
    spread = math.sqrt(
        0.5 * ((pi0 @ (x - m1) ** 2) / pi0.sum() + ((1 - pi0) @ (x - m0) ** 2) / (1 - pi0).sum())
    )
    delta = (mean(pi0 * one) - mean((1.0 - pi0) * zero)) / spread
    centre = (mean(pibar * one) - mean((1.0 - pibar) * zero)) / spread
    arm = frame[laws.TREATMENT].to_numpy().astype(np.int8)
    se = float(bands.null_form(lay, arm).se[2]) * math.sqrt(size / laws.N)
    z = bands.critical_value(L2_FAMILY)
    shift = abs(delta - centre) / se
    power = float(stats.norm.cdf(shift - z) + stats.norm.cdf(-shift - z))
    return {"value": value, "delta": delta, "centre": centre, "se": se, "power": power}


def population_l2(seed: int, size: int = POPULATION) -> dict[str, Any]:
    """P0-f: the grid's powers and the chosen ``c``, the smallest whose power reaches 0.88."""
    grid = [l2_power(value, seed, size) for value in L2_GRID]
    reaching = [row for row in grid if row["power"] >= POWER_BAND[0]]
    chosen = reaching[0] if reaching else None
    return {
        "grid": grid,
        "chosen": None if chosen is None else chosen["value"],
        "chosen_power": None if chosen is None else chosen["power"],
        "in_band": chosen is not None and chosen["power"] <= POWER_BAND[1],
    }


# ---- the statistic-alone groups -----------------------------------------------------------------


def iw_alone(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    """One draw's member statistics on the oracle score at the shipped floor.

    On independent rows both arms redraw at the default ``B`` of a binary fit's family
    (``m = 4``) from one redraw seed, each from its own named stream, with the cap reading a
    binary fit's two members; on clustered rows they use the clustered chi-square reference.
    """
    law = laws.LAWS[spec.law]
    value = float(spec.value or 0.0)
    seed = study.sample_seed(stream, spec.name, index)
    frame = laws.draw(spec.law, laws.N, seed, value)
    score = laws.oracle_score(law, frame["W1"].to_numpy(), frame["W2"].to_numpy(), value)
    d = frame[laws.TREATMENT].to_numpy(dtype=float)
    weights = laws.weights_of(law, frame)
    cluster = frame[laws.CLUSTER].to_numpy() if law.clustered else None
    redraws = None if law.clustered else study.redraw_seed(stream, spec.name, index)
    record: dict[str, Any] = {"value": value, "sample_seed": seed}
    (floor,) = study.FLOORS
    tag = f"f{floor:g}"
    common = {"seed": redraws, "work_rows": 2 * len(d)}
    one = laws.member_reading(d, score, weights, cluster, floor, name="propensity[1]", **common)
    zero = laws.member_reading(
        1.0 - d, 1.0 - score, weights, cluster, floor, name="propensity[0]", **common
    )
    expected = "chi_square_clustered" if law.clustered else "redraw"
    if one.reference != expected or (not law.clustered and one.draws != 2_000):
        raise RuntimeError(f"{spec.name}: {one.reference} with {one.draws} draws")
    record[f"p1_{tag}"] = one.p_value
    record[f"p0_{tag}"] = zero.p_value
    record[f"groups1_{tag}"] = len(one.groups)
    if law.clustered:
        record[f"p1_nocross_{tag}"] = laws.nocross_p(d, score, weights, floor)
        record[f"notpsd1_{tag}"] = float(one.omission == iw.IW_NOT_PSD)
    elif not law.weighted:
        record[f"p1_emp_{tag}"] = laws.empirical_p(d, score, floor)
    return record


def iw_large(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    """P0-d's fallback: ``propensity[1]`` of one ``n = 10^5`` draw of L1 on its oracle score,
    through the shipped member with the work cap patched (S1N's reading)."""
    value = float(spec.value or 0.0)
    seed = study.sample_seed(stream, spec.name, index)
    frame = laws.draw(spec.law, laws.LARGE_N, seed, value)
    record: dict[str, Any] = {"value": value, "sample_seed": seed}
    record.update(study.read_alone(frame, value))
    return record


def balance_alone(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    """One draw's bands on the oracle score, ``m = 2`` and ``m = 4``."""
    law = laws.LAWS[spec.law]
    value = float(spec.value or 0.0)
    seed = study.sample_seed(stream, spec.name, index)
    frame = laws.draw(spec.law, laws.N, seed, value)
    score = laws.oracle_score(law, frame["W1"].to_numpy(), frame["W2"].to_numpy(), value)
    treatment = frame[laws.TREATMENT].to_numpy(dtype=float)
    cluster = frame[laws.CLUSTER].to_numpy() if law.clustered else None
    redraws = study.balance_seed(stream, spec.name, index)
    record: dict[str, Any] = {"value": value, "sample_seed": seed}
    for m, functions in ((2, {}), (4, laws.TWO_FUNCTIONS)):
        matrix = laws.balance_matrix(frame, law, functions)
        found, observed, lay = laws.balance_alone(
            score, treatment, matrix, cluster=cluster, seed=redraws
        )
        expected = "normal_clustered" if law.clustered else "randomization"
        if found.reference != expected or found.family != m:
            raise RuntimeError(f"{spec.name}: {found.reference} on {found.family} rows")
        # A row is a finding when its SMD lies strictly outside its band, as
        # ``covariate_balance`` reads it; NaN bounds or a non-finite SMD are none.
        finite = np.isfinite(observed)
        outside = finite & ((observed < found.low) | (observed > found.high))
        record[f"bal{m}_any"] = float(outside.any())
        if not law.clustered:
            arm = treatment.astype(np.int8)
            form = bands.null_form(lay, arm)
            z = bands.critical_value(m)
            empirical = laws.empirical_se(lay, treatment)
            record[f"bal{m}_normal_any"] = float(
                np.any(np.abs(observed - form.centre) > z * form.se)
            )
            record[f"bal{m}_emp_any"] = float(
                np.any(np.abs(observed - form.centre) > z * empirical)
            )
    return record


# ---- the fit groups -----------------------------------------------------------------------------


def l2_value(directory: Path) -> float:
    """``fit-L2``'s ``c``: the population part's choice, read from ``pop-L2``'s chunk."""
    path = chunk_path(directory, ("pop-L2", 0, 1))
    if not path.exists():
        raise SystemExit(f"refused: fit-L2 needs the population part's chunk {path}")
    chosen = json.loads(pd.read_parquet(path)["payload"].iloc[0])["chosen"]
    if chosen is None:
        raise SystemExit("refused: P0-f found no c whose power reaches 0.88; fit-L2 cannot run")
    return float(chosen)


def estimator_reading(index: int, stream: str) -> dict[str, Any]:
    """One CTMLE (index 0) or DRTMLE (index 1) fit of L0, logistic treatment model: its reading.

    Both take the known outcome regression; DRTMLE's two signed reduced regressions take
    ordinary least squares (a classifier cannot serve them), its reduced probability the
    logistic model.
    """
    from sklearn.linear_model import LinearRegression

    from cleverly.estimators import CTMLE, DRTMLE
    from cleverly.validation.nuisance import nuisance_diagnostics

    name = ("CTMLE", "DRTMLE")[index]
    seed = study.sample_seed(stream, "fit-estimators", index)
    frame = laws.draw("L0", laws.N, seed, 0.0)
    common: dict[str, Any] = {
        "outcome_learner": laws.KnownOutcome(),
        "treatment_learner": laws.MainTermsLogistic(),
        "estimands": ("ate",),
        "random_state": study.fit_seed(stream, "fit-estimators", index),
    }
    if index == 1:
        common["reduced_outcome_learner"] = LinearRegression()
        common["reduced_mechanism_residual_learner"] = LinearRegression()
    estimator = (CTMLE if index == 0 else DRTMLE)(**common)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = estimator.fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"])
            report = nuisance_diagnostics(result.single())
    except Exception as error:  # recorded, not raised: this group is information only
        return {"method": name, "detail": json.dumps({"error": f"{type(error).__name__}: {error}"})}
    reading = report.weight_calibration
    detail: dict[str, Any] = {"omission": report.weight_calibration_omission}
    if reading is not None:
        detail["family_size"] = reading.family_size
        detail["tests"] = [
            {
                "name": t.name,
                "role": t.role,
                "tested": t.tested,
                "finding": t.finding,
                "p_value": None if not math.isfinite(t.p_value) else t.p_value,
                "statistic": None if not math.isfinite(t.statistic) else t.statistic,
                "df": t.df,
                "omission": t.omission,
            }
            for t in reading.tests
        ]
    return {"method": name, "detail": json.dumps(detail, sort_keys=True)}


def run_chunk(chunk: tuple[str, int, int], stream: str, l2: float | None) -> pd.DataFrame:
    """Every record of one chunk. A smoke's population groups use :data:`SMOKE_POPULATION` rows."""
    group, first, stop = chunk
    spec = GROUPS[group]
    rows: list[dict[str, Any]] = []
    for index in range(first, stop):
        start = time.perf_counter()
        if spec.kind == "population":
            seed = study.sample_seed(stream, group, index)
            size = SMOKE_POPULATION if stream == study.SMOKE_STREAM else POPULATION
            payload = (
                population_l2(seed, size)
                if spec.law == "L2"
                else population_l1(float(spec.value), seed, size)
            )
            row: dict[str, Any] = {"payload": json.dumps(payload, sort_keys=True)}
        elif spec.kind == "iw":
            row = iw_alone(spec, index, stream)
        elif spec.kind == "iw_large":
            row = iw_large(spec, index, stream)
        elif spec.kind == "balance":
            row = balance_alone(spec, index, stream)
        elif spec.kind == "estimators":
            row = estimator_reading(index, stream)
        else:
            design = study.GROUPS[str(spec.design)]
            value = l2 if spec.value is None else spec.value
            row = study.key_record(design, index, stream, name=group, value=value)
        row.update(group=group, replicate=index, stream=stream)
        row["seconds"] = time.perf_counter() - start
        rows.append(row)
    return pd.DataFrame(rows)


def _write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    frame.to_parquet(partial, index=False)
    os.replace(partial, path)


def run(
    output: Path,
    *,
    jobs: int,
    part: str,
    shard: tuple[int, int] | None = None,
    count: int | None = None,
    smoke: bool = False,
) -> int:
    """Run the unfinished chunks of a part (of one shard) into ``output``; returns chunks run."""
    stream = study.SMOKE_STREAM if smoke else study.PILOT_STREAM
    every = shard_chunks(PARTS[part], shard, count)
    todo = [c for c in every if not chunk_path(output, c).exists()]
    output.mkdir(parents=True, exist_ok=True)
    l2 = l2_value(output) if part == "fits" and any(c[0] == "fit-L2" for c in todo) else None
    log = output / "run.log"
    started = time.time()

    def note(text: str) -> None:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n")

    note(f"start part={part} shard={shard} stream={stream} todo={len(todo)} of {len(every)}")
    done = len(every) - len(todo)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(run_chunk, c, stream, l2): c for c in todo[: 2 * jobs]}
        queue = list(todo[2 * jobs :])
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                c = pending.pop(future)
                _write(future.result(), chunk_path(output, c))
                done += 1
                note(f"done {done}/{len(every)} {c[0]} {c[1]}-{c[2]} {time.time() - started:.0f}s")
                if queue:
                    nxt = queue.pop(0)
                    pending[pool.submit(run_chunk, nxt, stream, l2)] = nxt
    note(f"finished part={part} {done}/{len(every)}")
    return len(todo)


def merge(output: Path, directories: Sequence[Path], count: int | None = None) -> pd.DataFrame:
    """Join every shard's chunks of all parts; refuse a missing or doubled chunk.

    ``count`` is a smoke's cap, which sets the chunks expected.
    """
    found: dict[str, Path] = {}
    for directory in directories:
        for path in sorted((directory / "chunks").glob("*.parquet")):
            if path.name in found:
                raise SystemExit(f"refused: chunk {path.name} in {found[path.name]} and {path}")
            found[path.name] = path
    expected = {chunk_path(Path("."), c).name for c in shard_chunks(GROUPS, None, count)}
    missing = sorted(expected - set(found))
    if missing:
        raise SystemExit(f"refused: {len(missing)} chunks missing, first {missing[0]}")
    frame = pd.concat(
        [pd.read_parquet(found[name]) for name in sorted(expected)], ignore_index=True
    )
    output.mkdir(parents=True, exist_ok=True)
    _write(frame, output / "p0-records.parquet")
    return frame


# ---- the summary: every gate read by code -------------------------------------------------------


def _rate(values: Any, *, unfavourable: bool) -> dict[str, Any]:
    """Count, rate and both 99% Clopper-Pearson bounds of a 0/1/nan column.

    ``unfavourable`` counts an unreadable value (``nan``) as a rejection (the size side).
    """
    v = np.asarray(values, dtype=float)
    missing = ~np.isfinite(v)
    hits = (missing | (v == 1.0)) if unfavourable else (~missing & (v == 1.0))
    k, r = int(hits.sum()), int(v.size)
    if r == 0:
        return {"rejections": 0, "replicates": 0, "rate": None, "low": None, "high": None}
    return {
        "rejections": k,
        "replicates": r,
        "unreadable": int(missing.sum()),
        "rate": k / r,
        "low": float(study.lower_bound(k, r)),
        "high": float(study.upper_bound(k, r)),
    }


def _below(values: Any, level: float) -> np.ndarray:
    """1/0 for ``p < level``, ``nan`` where ``p`` is."""
    p = np.asarray(values, dtype=float)
    return np.where(np.isfinite(p), (p < level).astype(float), np.nan)


def _group(records: pd.DataFrame, name: str) -> pd.DataFrame:
    return records.loc[records["group"] == name]


def _payload(records: pd.DataFrame, name: str) -> dict[str, Any] | None:
    rows = _group(records, name)
    return None if rows.empty else json.loads(rows["payload"].iloc[0])


#: P0-d's ceiling on the 99% upper bound of the member-level rejection.
FLOOR_CEILING: Final[float] = 0.01875
#: P0-a's slope band and rule-rate ceiling; P0-b's gap and share; P0-c's detection floor.
SLOPE_BAND: Final[tuple[float, float]] = (0.95, 1.05)
SLOPE_RULE_CEILING: Final[float] = 0.10
GAP_FLOOR: Final[float] = 0.25
LARGEST_SHARE: Final[float] = 0.80
DETECTION_SHARE: Final[float] = 0.90
#: P0-e's floor on the cross-term-dropped rejection; P0-g's ratio band; P0-h's ceiling.
CROSS_FLOOR: Final[float] = 0.15
RATIO_DIAGNOSE: Final[tuple[float, float]] = (0.90, 1.10)
BALANCE_CEILING: Final[float] = 0.075


def gate_reference(records: pd.DataFrame) -> dict[str, Any]:
    """P0-d: the redraw reference's member-level rejection of ``propensity[1]`` at ``0.0125`` on
    L0 and L1 oracle scores, each with a 99% upper bound at most 0.01875 (the reference is exact
    there, so a failure is a code defect and stops P0), and the large-call fallback's member
    rate on L1 at ``n = 10^5``, whose upper bound sets S1N's form (plan 2.3)."""
    out: dict[str, Any] = {"rates": {}}
    (floor,) = study.FLOORS
    tag = f"f{floor:g}"
    passing = True
    for group in ("iw-L0", "iw-L1"):
        rows = _group(records, group)
        reading = _rate(_below(rows[f"p1_{tag}"], study.MEMBER_LEVEL), unfavourable=True)
        out["rates"][f"{group}/{tag}"] = reading
        passing &= reading["high"] is not None and reading["high"] <= FLOOR_CEILING
    large = _group(records, "iw-L1-large")
    fallback = _rate(
        large["p1_large_rej"] if "p1_large_rej" in large else pd.Series(dtype=float),
        unfavourable=True,
    )
    admission = fallback["high"]
    rule, bound, replicates = study.s1n_form(admission)
    out["fallback"] = fallback
    out["S1N"] = {
        "admission": admission,
        "rule": rule if admission is not None else None,
        "bound": bound if admission is not None else None,
        "replicates": replicates if admission is not None else None,
        "form": study.large_call_form(admission),
    }
    out.update(chosen=floor if passing else None, passes=passing, stop=not passing)
    return out


def gate_l1(records: pd.DataFrame, floor: float) -> dict[str, Any]:
    """P0-a to P0-c on each L1 rung at the chosen floor; the chosen rung is the first passing."""
    tag = f"f{floor:g}"
    rungs: dict[str, Any] = {}
    chosen = None
    for value in laws.L1_LADDER:
        rows = _group(records, f"fit-L1-{value:g}")
        population = _payload(records, f"pop-L1-{value:g}")
        slope = float(rows["slope"].mean()) if len(rows) else math.nan
        rule = _rate(rows["slope_finding"], unfavourable=True)
        a = (
            SLOPE_BAND[0] <= slope <= SLOPE_BAND[1]
            and rule["rate"] is not None
            and (rule["rate"] <= SLOPE_RULE_CEILING)
        )
        gap = None if population is None else population[f"gap_{tag}"]
        largest = rows[f"low1_{tag}"].to_numpy(dtype=float)
        share = float(np.mean(largest == 1.0)) if largest.size else math.nan
        b = gap is not None and gap >= GAP_FLOOR and share >= LARGEST_SHARE
        detect = _rate(_below(rows[f"p1_{tag}"], study.MEMBER_LEVEL), unfavourable=False)
        c = detect["rate"] is not None and detect["rate"] >= DETECTION_SHARE
        rungs[f"{value:g}"] = {
            "P0-a": {"slope_mean": slope, "rule": rule, "passes": bool(a)},
            "P0-b": {"population": population, "largest_share": share, "passes": bool(b)},
            "P0-c": {
                "member_rejection": detect,
                "arm0_member_rejection": _rate(
                    _below(rows[f"p0_{tag}"], study.MEMBER_LEVEL), unfavourable=False
                ),
                "any_finding": _rate(rows[f"iw_any_{tag}"], unfavourable=False),
                "passes": bool(c),
            },
            "unweighted_any": _rate(rows["unweighted_any"], unfavourable=False),
            "passes": bool(a and b and c),
        }
        if chosen is None and a and b and c:
            chosen = value
    return {"rungs": rungs, "chosen": chosen, "stop": chosen is None}


def gate_cluster(records: pd.DataFrame, floor: float) -> dict[str, Any]:
    """P0-e: the first ``sigma_b`` rung whose cross-term-dropped member rejects at 0.05 in at
    least 15% of the LC oracle draws; the clustered form's size is recorded beside it."""
    tag = f"f{floor:g}"
    rungs: dict[str, Any] = {}
    chosen = None
    for value in laws.SIGMA_LADDER:
        rows = _group(records, f"iw-LC-{value:g}")
        dropped = _rate(_below(rows[f"p1_nocross_{tag}"], study.LEVEL), unfavourable=False)
        ok = dropped["rate"] is not None and dropped["rate"] >= CROSS_FLOOR
        rungs[f"{value:g}"] = {
            "dropped": dropped,
            "clustered": _rate(_below(rows[f"p1_{tag}"], study.LEVEL), unfavourable=True),
            "clustered_member": _rate(
                _below(rows[f"p1_{tag}"], study.MEMBER_LEVEL), unfavourable=True
            ),
            "not_psd_share": float(rows[f"notpsd1_{tag}"].mean()) if len(rows) else None,
            "passes": bool(ok),
        }
        if chosen is None and ok:
            chosen = value
    return {"rungs": rungs, "chosen": chosen, "stop": chosen is None}


def gate_ratio(records: pd.DataFrame) -> dict[str, Any]:
    """P0-g: the SE ratio of ``W1`` on the L0 oracle fits and its bootstrap SD; in [0.90, 1.10]."""
    rows = _group(records, "fit-L0-oracle")
    smd = rows["w1_smd"].to_numpy(dtype=float)
    se = rows["w1_se"].to_numpy(dtype=float)
    finite = np.isfinite(smd) & np.isfinite(se)
    if not finite.any():
        return {"ratio": None, "passes": False}
    seed = study.stream_seed(study.STUDY, "P0-g", "bootstrap")
    draws = study.ratio_draws(smd[finite], se[finite], seed)
    ratio = float(se[finite].mean() / smd[finite].std(ddof=1))
    return {
        "ratio": ratio,
        "bootstrap_sd": float(draws.std(ddof=1)),
        "fits": int(finite.sum()),
        "passes": RATIO_DIAGNOSE[0] <= ratio <= RATIO_DIAGNOSE[1],
    }


def gate_balance(records: pd.DataFrame, sigma: float | None, floor: float) -> dict[str, Any]:
    """P0-h: the redraw reference's oracle sizes (a failure is a code defect), the clustered
    normal sizes at the chosen ``sigma_b`` (a failure leaves the clustered band descriptive),
    and the rates the design test reads (B2L, B2N); plus the records for the docs."""
    oracle = _group(records, "bal-L0")
    out: dict[str, Any] = {"oracle": {}, "oracle_alternatives": {}}
    defect = False
    for m in (2, 4):
        reading = _rate(oracle[f"bal{m}_any"], unfavourable=True)
        out["oracle"][f"m{m}"] = reading
        defect |= not (reading["high"] is not None and reading["high"] <= BALANCE_CEILING)
        for form in ("normal", "emp"):
            out["oracle_alternatives"][f"{form}_m{m}"] = _rate(
                oracle[f"bal{m}_{form}_any"], unfavourable=True
            )
    out["oracle_passes"] = not defect
    clustered: dict[str, Any] = {}
    for value in laws.SIGMA_LADDER:
        rows = _group(records, f"bal-LC-{value:g}")
        clustered[f"{value:g}"] = {
            f"m{m}": _rate(rows[f"bal{m}_any"], unfavourable=True) for m in (2, 4)
        }
    out["clustered"] = clustered
    if sigma is not None:
        at = clustered[f"{sigma:g}"]
        out["clustered_gated"] = all(
            at[m]["high"] is not None and at[m]["high"] <= BALANCE_CEILING for m in ("m2", "m4")
        )
    logit = _group(records, "fit-L0-logit")
    out["learned"] = {
        "B2L_family": _rate(logit["bal4_any"], unfavourable=True),
        "normal_family": _rate(logit["bal4_normal_any"], unfavourable=True),
    }
    large = _group(records, "fit-large")
    out["large"] = {
        key: _rate(large[column], unfavourable=column != "lgb_control")
        for key, column in (
            ("m4", "lg4_any"),
            ("m20", "lg20_any"),
            ("bound", "lgb_any"),
            ("control", "lgb_control"),
        )
    }
    out["large"]["clipped_share_mean"] = float(large["lgb_clipped"].mean()) if len(large) else None
    l2 = _group(records, "fit-L2")
    out["detection"] = {
        "value": float(l2["value"].iloc[0]) if len(l2) else None,
        "B3_power": _rate(l2["b3_finding"], unfavourable=False),
    }
    return out


def measured_rates(records: pd.DataFrame, decisions: Mapping[str, Any]) -> dict[str, float | None]:
    """The rate each gated declared cell's pass probability is recomputed at (plan 5.3)."""
    floor = decisions["floor"]
    sigma = decisions["LC_sigma_b"]
    l1 = decisions["L1_interaction"]
    if floor is None:
        return {}
    tag = f"f{floor:g}"

    def rate(group: str, column: str, *, level: float | None = None, size: bool) -> float | None:
        rows = _group(records, group)
        if rows.empty:
            return None
        values = rows[column] if level is None else _below(rows[column], level)
        return _rate(values, unfavourable=size)["rate"]

    out: dict[str, float | None] = {
        "S1N": rate("iw-L1-large", "p1_large_rej", size=True),
        "S1": rate("iw-L0", f"p1_{tag}", level=study.LEVEL, size=True),
        "S2": rate("fit-L0-oracle", f"iw_any_{tag}", size=True),
        "S4": rate("iw-LW", f"p1_{tag}", level=study.LEVEL, size=True),
        "F1": rate("fit-L0-logit", f"iw_any_{tag}", size=True),
        "M1": rate("fit-L0-logit", "iw_mut_any", size=False),
        "B2": rate("bal-L0", "bal2_any", size=True),
        "B2L": rate("fit-L0-logit", "bal4_any", size=True),
        "B2N__m4": rate("fit-large", "lg4_any", size=True),
        "B2N__m20": rate("fit-large", "lg20_any", size=True),
        "B2N__bound": rate("fit-large", "lgb_any", size=True),
        "B2N__control": rate("fit-large", "lgb_control", size=False),
        "B3": rate("fit-L2", "b3_finding", size=False),
    }
    if sigma is not None:
        out["S3"] = rate(f"iw-LC-{sigma:g}", f"p1_{tag}", level=study.LEVEL, size=True)
        out["S3c"] = rate(f"iw-LC-{sigma:g}", f"p1_nocross_{tag}", level=study.LEVEL, size=False)
        out["B2C__m2"] = rate(f"bal-LC-{sigma:g}", "bal2_any", size=True)
        out["B2C__m4"] = rate(f"bal-LC-{sigma:g}", "bal4_any", size=True)
    if l1 is not None:
        out["D1"] = rate(f"fit-L1-{l1:g}", f"iw_any_{tag}", size=False)
    return out


def records_for_docs(records: pd.DataFrame, floor: float | None) -> dict[str, Any]:
    """The readings P0 records for the docs and not as gates (plan 5.2)."""
    out: dict[str, Any] = {}
    if floor is not None:
        tag = f"f{floor:g}"
        for group in ("iw-L0", "iw-L1"):
            rows = _group(records, group)
            out[f"empirical_variance/{group}"] = {
                "level_0.05": _rate(_below(rows[f"p1_emp_{tag}"], study.LEVEL), unfavourable=True),
                "member_level": _rate(
                    _below(rows[f"p1_emp_{tag}"], study.MEMBER_LEVEL), unfavourable=True
                ),
            }
        lw = _group(records, "iw-LW")
        out["weighted_size"] = _rate(_below(lw[f"p1_{tag}"], study.LEVEL), unfavourable=True)
        lh = _group(records, "fit-LH")
        out["LH"] = {
            "member_0.05": _rate(_below(lh[f"p1_{tag}"], study.LEVEL), unfavourable=True),
            "rule": _rate(lh[f"iw_any_{tag}"], unfavourable=True),
            "slope_any": _rate(lh["slope_any"], unfavourable=True),
            "balance_m20": _rate(lh["bal20_any"], unfavourable=True),
        }
    estimators = _group(records, "fit-estimators")
    out["estimators"] = {
        str(row["method"]): json.loads(row["detail"]) for _, row in estimators.iterrows()
    }
    return out


def summarize(records: pd.DataFrame) -> dict[str, Any]:
    """Every gate of P0, the decisions they make, the measured rates, and the stop state."""
    floor = gate_reference(records)
    chosen_floor = floor["chosen"]
    l1 = gate_l1(records, chosen_floor) if chosen_floor is not None else None
    cluster = gate_cluster(records, chosen_floor) if chosen_floor is not None else None
    population = _payload(records, "pop-L2")
    sigma = None if cluster is None else cluster["chosen"]
    decisions: dict[str, Any] = {
        "floor": chosen_floor,
        "L1_interaction": None if l1 is None else l1["chosen"],
        "LC_sigma_b": sigma,
        "L2_interaction": None if population is None else population["chosen"],
    }
    balance = gate_balance(records, sigma, chosen_floor or 10.0)
    ratio = gate_ratio(records)
    stops = [
        name
        for name, failed in (
            ("P0-d: redraw size on oracle scores (code defect)", chosen_floor is None),
            ("P0-a to P0-c: no L1 rung passes", l1 is not None and l1["stop"]),
            ("P0-e: no sigma_b rung passes", cluster is not None and cluster["stop"]),
            ("P0-f: no c in the power band", population is None or not population["in_band"]),
            ("P0-g: SE ratio outside [0.90, 1.10]", not ratio["passes"]),
            ("P0-h: redraw size on oracle scores (code defect)", not balance["oracle_passes"]),
        )
        if failed
    ]
    timing = {
        str(group): {
            "keys": len(rows),
            "seconds_mean": float(rows["seconds"].mean()),
            "seconds_total": float(rows["seconds"].sum()),
        }
        for group, rows in records.groupby("group", sort=True)
    }
    return {
        "decisions": decisions,
        "P0-d": floor,
        "P0-a_to_c": l1,
        "P0-e": cluster,
        "P0-f": population,
        "P0-g": ratio,
        "P0-h": balance,
        "measured_rates": measured_rates(records, decisions),
        "for_docs": records_for_docs(records, chosen_floor),
        "timing": timing,
        "stop": stops,
    }


def clean(value: Any) -> Any:
    """``value`` with every non-finite float replaced by ``None`` (JSON has no NaN)."""
    if isinstance(value, Mapping):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _shard(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"([0-9]+)/([0-9]+)", text)
    if match is None:
        raise SystemExit(f"refused: --shard takes i/k, not {text!r}")
    return int(match.group(1)), int(match.group(2))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="inverse_weight_calibration_pilot")
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run")
    go.add_argument("--output", type=Path, required=True)
    go.add_argument("--jobs", type=int, default=1)
    go.add_argument("--part", choices=sorted(PARTS), required=True)
    go.add_argument("--shard", type=_shard, default=None)
    go.add_argument("--count", type=int, default=None)
    go.add_argument("--smoke", action="store_true")
    join = commands.add_parser("merge")
    join.add_argument("--output", type=Path, required=True)
    join.add_argument("--count", type=int, default=None)
    join.add_argument("directories", type=Path, nargs="+")
    report = commands.add_parser("summary")
    report.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    if arguments.command == "run":
        if not arguments.smoke and arguments.count is not None:
            raise SystemExit("refused: --count caps a smoke; pass --smoke")
        run(
            arguments.output,
            jobs=arguments.jobs,
            part=arguments.part,
            shard=arguments.shard,
            count=arguments.count,
            smoke=arguments.smoke,
        )
    elif arguments.command == "merge":
        merge(arguments.output, arguments.directories, arguments.count)
    else:
        records = pd.read_parquet(arguments.output / "p0-records.parquet")
        summary = clean(summarize(records))
        text = json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n"
        (arguments.output / "p0-summary.json").write_text(text, encoding="utf-8")
        sys.stdout.write(
            json.dumps({"decisions": summary["decisions"], "stop": summary["stop"]}) + "\n"
        )


if __name__ == "__main__":
    main()


__all__ = [
    "GROUPS",
    "PARTS",
    "SUMMARY",
    "chunks",
    "merge",
    "run",
    "shard_chunks",
    "summarize",
]
