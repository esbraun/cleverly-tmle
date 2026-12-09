r"""Pilot P0-C of X132 Part C (plan C section 5.2, plans repository), on its own seed stream.

P0-C decides the references the families part ships: the mediation compatibility member's
chi-square sandwich (2.1), the continuous-time survival cumulative member's skip redraw and,
above the stored-step cap, its endpoint redraw (2.2), the continuous-time bands' normal reference
per row kind (2.3), and the continuous-time longitudinal endpoint redraw (2.4). Every key draws
from :data:`PILOT_STREAM` (a smoke from :data:`SMOKE_STREAM`); no declared group reads either.

=================  ======  ======================================================================
group              keys    what it reads
=================  ======  ======================================================================
``med-S``          10,000  an oracle mediation fit (law S, ``n = 2000``, the true mechanisms fitted
                           as learners): every member's p-value, the compatibility member's
                           statistic, the family-wise finding under the shipped rule
``cs-ties``        10,000  the survival reading at the true propensity and censoring retention
                           (law ``ties``, ``n = 2000``, tied times), stored steps (skip redraw):
                           each member's p-value, the family-wise finding
``cs-heavy``       12,500  law ``heavy`` (99th percentile of the weight above 50), ``n = 4000``,
                           the reading built with the learned family's size (:data:`CS_FAMILY`)
                           twice: steps dropped (the endpoint redraw, as above the cap) and kept
                           (skip redraw), the chi-square p-value of the same statistic, and the
                           largest step hazard
``band-floor``     10,000  ``covariate_balance`` at the truth (law ``floor``, ``n = 2000``, the
                           floor binding on up to about 5% of the known rows): each banded row's
                           p-value and finding, the family-wise finding and tested rows per row
                           kind
``band-censor``    10,000  the same on law ``censor`` (heavy censoring; review C MA1)
``cl-ref``         200     a cross-fitted continuous-time longitudinal fit (law CT-day, ``n =
                           1000``, its correct learners): per regime, the cumulative member's
                           redraw null drawn exactly and by the endpoint form on the same steps
                           (:data:`CL_DRAWS` each) and the chi-square, their upper quantiles at
                           the fit's own family's level, each candidate's size under the exact
                           null (the exact draws at or above its quantile), and the fit's
                           members' p-values
``time-<n>``       3       a cross-fitted survival fit at ``n`` in {2,000, 10,000} on law ``ties``
                           with its times left untied: the fit, the reading and the balance
                           timed, the stored pairs and whether the fit is above the cap
=================  ======  ======================================================================

**Gates.** :func:`summarize` reads every gate. A *candidate* gate decides whether a form ships
(the compatibility reference, each above-cap form, each band row kind); its failure selects the
declared fallback. A *stop* gate checks what ships whatever the decisions: the mediation and
``cs-ties`` family-wise rates, the ``cs-ties`` cumulative members, each band group's family-wise
rate over the rows that ship (the confounding rows and the gated kinds, read at 0.05 over their
count), and the timing fits' family size. ``stop`` lists the stop
gates that failed; any one halts the declared study.

**Running.** ``python -m tests.studies.inverse_weight_calibration_families_pilot run --output
DIR --jobs J --part mediation|survival|bands|longitudinal|timing [--shard i/k] [--count K
--smoke]``. A finished chunk is written to ``DIR/chunks/`` atomically and a rerun into the same
``DIR`` skips it. ``merge --output OUT DIR1 ... DIRk`` joins the chunks into
``OUT/p0c-records.parquet`` and refuses a missing or doubled chunk; ``summary --output OUT``
writes ``OUT/p0c-summary.json``, every gate read by code (:func:`summarize`).
"""

from __future__ import annotations

import argparse
import hashlib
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

from cleverly.utils.quantiles import beta_quantile
from tests.studies import _inverse_weight_families_laws as laws

#: The root seed of P0-C's draws.
SEED: Final[int] = 2026120601
PILOT_STREAM: Final[str] = "x132-p0c"
SMOKE_STREAM: Final[str] = "x132-p0c-smoke"
#: The family-wise error rate of a calibration family.
ALPHA: Final[float] = 0.05
#: The reference gate's level (A's P0-d form).
REFERENCE_LEVEL: Final[float] = 0.0125
#: The calibration family of a learned continuous-time survival fit: one slope and four
#: members (measured on law CS's correct cross-fitted fit; the summary checks the timing fits').
CS_FAMILY: Final[int] = 5
#: The draws of each ``cl-ref`` null (exact and endpoint), so the quantile at ``0.05 / m`` rests
#: on about 100 draws above it.
CL_DRAWS: Final[int] = 30_000


@dataclass(frozen=True)
class PilotGroup:
    """One pilot group: its name (which labels its seeds), kind, law, ``n`` and keys."""

    name: str
    kind: str
    law: str
    keys: int
    n: int = 2_000


def _groups() -> dict[str, PilotGroup]:
    out = [
        PilotGroup("med-S", "mediation", "S", 10_000),
        PilotGroup("cs-ties", "survival", "ties", 10_000),
        PilotGroup("cs-heavy", "survival", "heavy", 2_500 * CS_FAMILY, n=4_000),
        PilotGroup("band-floor", "bands", "floor", 10_000),
        PilotGroup("band-censor", "bands", "censor", 10_000),
        PilotGroup("cl-ref", "longitudinal", "ct_day", 200, n=1_000),
        PilotGroup("time-2000", "timing", "ties", 3),
        PilotGroup("time-10000", "timing", "ties", 3, n=10_000),
    ]
    return {group.name: group for group in out}


GROUPS: Final[Mapping[str, PilotGroup]] = _groups()
PARTS: Final[Mapping[str, tuple[str, ...]]] = {
    part: tuple(g for g, v in GROUPS.items() if v.kind == kind)
    for part, kind in (
        ("mediation", "mediation"),
        ("survival", "survival"),
        ("bands", "bands"),
        ("longitudinal", "longitudinal"),
        ("timing", "timing"),
    )
}
CHUNK: Final[Mapping[str, int]] = {
    "mediation": 50,
    "survival": 50,
    "bands": 25,
    "longitudinal": 1,
    "timing": 1,
}


# ---- seeds --------------------------------------------------------------------------------------


def _digest(*labels: str | int) -> int:
    text = "\x1f".join(str(label) for label in labels).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def sample_seed(stream: str, group: str, index: int) -> int:
    """The 64-bit draw seed of replicate ``index`` of ``group``."""
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(_digest("sample", stream, group, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def fit_seed(stream: str, group: str, index: int) -> int:
    """The fit's and the reading's ``random_state``, a separate 32-bit stream."""
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(_digest("fit", stream, group, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


# ---- the records --------------------------------------------------------------------------------


def _members(reading: Any) -> dict[str, Any]:
    level = reading.level
    out = {}
    for test in reading.tests:
        p = float(test.p_value)
        out[test.name] = {
            "p": p if math.isfinite(p) else None,
            "tested": bool(test.tested),
            "finding": bool(test.finding),
            "below_level": bool(test.tested and math.isfinite(p) and p < level),
            "reference": test.reference,
            "statistic": float(test.statistic) if math.isfinite(test.statistic) else None,
            "df": int(test.df),
        }
    return out


def mediation_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    from cleverly.validation import inverse_weight_calibration
    from tests.studies import _learner_assessment_families_laws as families

    seed = fit_seed(stream, spec.name, index)
    frame = families.draw("S", sample_seed(stream, spec.name, index) % (2**32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = families.fit("oracle-M", frame, seed)
    reading = inverse_weight_calibration(result, random_state=seed)
    members = _members(reading)
    payload = {
        "family": int(reading.family_size),
        "members": members,
        "any": any(m["finding"] for m in members.values()),
    }
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


def _survival_reading(result: Any, slopes: int, seed: int) -> Any:
    from cleverly.validation import _weight_survival as ws

    return ws.cs_weight_reading(result, slopes=slopes, seed=seed)


def survival_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    from scipy.stats import chi2

    seed = fit_seed(stream, spec.name, index)
    drawn = laws.survival_draw(spec.law, spec.n, sample_seed(stream, spec.name, index))
    payload: dict[str, Any] = {
        "weight_p99": laws.weight_tail(drawn, laws.survival_floor(spec.n)),
        "pairs": None,
    }
    if spec.law == "heavy":
        # The learned family's level and redraws; the steps dropped give the endpoint redraw.
        kept = laws.oracle_survival(drawn, seed)
        dropped = laws.oracle_survival(drawn, seed, cap=False)
        exact = _survival_reading(kept, CS_FAMILY - 4, seed)
        endpoint = _survival_reading(dropped, CS_FAMILY - 4, seed)
        payload["pairs"] = int(kept.record.censoring_steps.pairs)
        payload["max_hazard"] = float(kept.record.censoring_steps.max_hazard)
        payload["family"] = int(endpoint.family_size)
        payload["exact"] = _members(exact)
        payload["endpoint"] = _members(endpoint)
        payload["any"] = {
            form: any(m["finding"] for m in payload[form].values())
            for form in ("exact", "endpoint")
        }
        payload["chi_square"] = {
            name: (
                float(chi2.sf(m["statistic"], m["df"]))
                if m["statistic"] is not None and m["df"] > 0
                else None
            )
            for name, m in payload["endpoint"].items()
        }
    else:
        result = laws.oracle_survival(drawn, seed)
        reading = _survival_reading(result, 0, seed)
        members = _members(reading)
        payload["pairs"] = int(result.record.censoring_steps.pairs)
        payload["family"] = int(reading.family_size)
        payload["members"] = members
        payload["any"] = any(m["finding"] for m in members.values())
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


def bands_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    from cleverly.sensitivity import balance_time as bt

    seed = fit_seed(stream, spec.name, index)
    drawn = laws.survival_draw(spec.law, spec.n, sample_seed(stream, spec.name, index))
    result = laws.oracle_survival(drawn, seed)
    table = bt._continuous(result, 0.1, random_state=seed)
    rows = [
        {
            "diagnostic": row.diagnostic,
            "exposure": row.exposure,
            "history": row.history,
            "covariate": row.covariate,
            "p": row.smd_weighted_p if math.isfinite(row.smd_weighted_p) else None,
            "finding": bool(row.finding),
            "banded": bool(math.isfinite(row.smd_null_low)),
        }
        for row in table.rows
    ]
    payload = {
        "family": int(table.family_size),
        "reference": table.reference,
        "rows": rows,
        "tested": {
            kind: sum(r["diagnostic"] == kind and r["p"] is not None for r in rows)
            for kind in ("confounding", "joint", "censoring")
        },
        "any": {
            kind: any(r["finding"] for r in rows if r["diagnostic"] == kind)
            for kind in ("confounding", "joint", "censoring")
        },
        "note": table.band_note,
    }
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


def cl_nulls(runs: Any, family: int, draws: int, seed: int) -> dict[str, Any]:
    """The cumulative member's redraw null of one regime, drawn exactly and by the endpoint
    form on the same steps and groups, and each one's quantile at ``0.05 / family``."""
    from cleverly.validation import _weight_cl as wc
    from cleverly.validation._weight_calibration import IW_FLOOR

    G = runs.moment.shape[1]
    group_of = wc._merge(runs.expected[:, 0], runs.expected[:, 1], IW_FLOOR)
    if group_of.max() < 0:
        return {"tested": False}
    before = np.asarray(runs.decision_before, dtype=float)
    reached = before / np.asarray(runs.decision_pi, dtype=float)
    bins = np.minimum(np.searchsorted(runs.edges, np.log(reached), side="left"), G - 1)
    decision_group = group_of[bins] if before.size else np.empty(0, dtype=np.int64)
    count = int(group_of.max()) + 1
    variance = np.zeros(count)
    inside = decision_group >= 0
    np.add.at(variance, decision_group[inside], (before * (reached - before))[inside])
    for b in range(G):
        if group_of[b] >= 0:
            variance[group_of[b]] += float(np.sum(runs.variance[:, b]))
    from scipy.stats import chi2

    q = 1.0 - ALPHA / family
    df = int(np.sum(variance > 0.0))
    out: dict[str, Any] = {"tested": True, "groups": count, "df": df}
    out["chi_square_q"] = float(chi2.ppf(q, df)) if df else None
    nulls = {}
    for name, exact in (("exact", True), ("endpoint", False)):
        rng = np.random.default_rng([seed, int(exact)])
        drawn = wc._redraws(runs, group_of, decision_group, variance, draws, rng, exact)
        nulls[name] = drawn
        out[f"{name}_q"] = float(np.quantile(drawn, q))
        out[f"{name}_mean"] = float(drawn.mean())
    # The size each candidate's critical value has under the exact redraw's null.
    for name in ("endpoint", "chi_square"):
        critical = out[f"{name}_q"]
        out[f"{name}_tail"] = (
            None if critical is None else float(np.mean(nulls["exact"] >= critical))
        )
    out["level"] = ALPHA / family
    return out


def longitudinal_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    from cleverly.validation import inverse_weight_calibration
    from tests.studies import continuous_time_longitudinal as study
    from tests.studies import continuous_time_longitudinal_law as ct

    seed = fit_seed(stream, spec.name, index)
    frame = ct.SAMPLERS[spec.law](spec.n, sample_seed(stream, spec.name, index) % (2**32))
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.fit_with(frame, replace_seed(study.engine(tuple(ct.REGIMES)), seed))
    fitted = time.perf_counter()
    learned = inverse_weight_calibration(result, random_state=seed)
    family = int(learned.family_size)
    regimes = {}
    for label, runs in zip(result.record.regimes, result.record.step_runs, strict=True):
        nulls = cl_nulls(runs, family, CL_DRAWS, seed)
        nulls["max_hazard"] = float(runs.max_hazard)
        nulls["stored"] = runs.omega is not None
        regimes[str(label)] = nulls
    payload = {
        "family": int(learned.family_size),
        "regimes": regimes,
        "members": _members(learned),
        "seconds_fit": fitted - started,
    }
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


def replace_seed(estimator: Any, seed: int) -> Any:
    """``estimator`` with ``random_state`` set to ``seed``."""
    estimator.random_state = int(seed)
    return estimator


def timing_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    from cleverly.sensitivity import covariate_balance
    from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard
    from cleverly.survival._censoring_steps import PAIR_CAP
    from cleverly.validation import inverse_weight_calibration
    from tests.studies._learner_assessment_families_laws import glm_logistic

    seed = fit_seed(stream, spec.name, index)
    # Untied times, so the stored steps grow as a real data set's and can pass the cap.
    drawn = laws.survival_draw(spec.law, spec.n, sample_seed(stream, spec.name, index), tied=False)
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ContinuousSurvivalTMLE(
            list(laws.HORIZONS),
            cross_fit=True,
            n_folds=5,
            hazard_library=[CoxHazard("main")],
            censoring_library=[CoxHazard("main")],
            treatment_learner=glm_logistic(),
            random_state=seed,
        ).fit(
            laws.frame(drawn),
            time="time",
            event="event",
            treatment="A",
            baseline=list(laws.BASELINE),
        )
    fitted = time.perf_counter()
    reading = inverse_weight_calibration(result, random_state=seed)
    read = time.perf_counter()
    covariate_balance(result)
    balanced = time.perf_counter()
    steps = result.record.censoring_steps
    payload = {
        "n": spec.n,
        "family": int(reading.family_size),
        "pairs": int(steps.pairs),
        "above_cap": steps.omega is None,
        "max_hazard": float(steps.max_hazard),
        "cap": PAIR_CAP,
        "seconds_fit": fitted - started,
        "seconds_reading": read - fitted,
        "seconds_balance": balanced - read,
    }
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


# ---- chunks, runs and the merge -----------------------------------------------------------------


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


READERS: Final = {
    "mediation": mediation_record,
    "survival": survival_record,
    "bands": bands_record,
    "longitudinal": longitudinal_record,
    "timing": timing_record,
}


def run_chunk(chunk: tuple[str, int, int], stream: str) -> pd.DataFrame:
    """Every record of one chunk."""
    from threadpoolctl import threadpool_limits

    group, first, stop = chunk
    spec = GROUPS[group]
    reader = READERS[spec.kind]
    rows = []
    with threadpool_limits(1):
        for index in range(first, stop):
            start = time.perf_counter()
            row = reader(spec, index, stream)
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
    stream = SMOKE_STREAM if smoke else PILOT_STREAM
    every = shard_chunks(PARTS[part], shard, count)
    todo = [c for c in every if not chunk_path(output, c).exists()]
    output.mkdir(parents=True, exist_ok=True)
    log = output / "run.log"
    started = time.time()

    def note(text: str) -> None:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n")

    note(f"start part={part} shard={shard} stream={stream} todo={len(todo)} of {len(every)}")
    done = len(every) - len(todo)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(run_chunk, c, stream): c for c in todo[: 2 * jobs]}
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
                    pending[pool.submit(run_chunk, nxt, stream)] = nxt
    note(f"finished part={part} {done}/{len(every)}")
    return len(todo)


def merge(output: Path, directories: Sequence[Path], count: int | None = None) -> pd.DataFrame:
    """Join every shard's chunks of all parts; refuse a missing or doubled chunk."""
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
    _write(frame, output / "p0c-records.parquet")
    return frame


# ---- the summary: every gate read by code -------------------------------------------------------

#: The family-wise gate: the rate's 99% upper bound.
FAMILY_CEILING: Final[float] = 0.075
#: The reference and tail gates' bounds, as multiples of their level.
HIGH: Final[float] = 1.5
LOW: Final[float] = 0.4
#: ``cl-ref``: the largest share of regimes whose size exceeds ``HIGH`` times their level.
CL_SHARE: Final[float] = 0.10
#: The family size of a learned survival fit that :data:`CS_FAMILY` assumes, checked on the
#: timing fits.
TIMING_FAMILY: Final[int] = CS_FAMILY


def upper(k: int, r: int) -> float:
    return 1.0 if k >= r else float(beta_quantile(0.99, k + 1, r - k))


def lower(k: int, r: int) -> float:
    return 0.0 if k <= 0 else float(beta_quantile(0.01, k, r - k + 1))


def _rate(hits: Sequence[bool]) -> dict[str, Any]:
    k, r = int(sum(bool(h) for h in hits)), len(hits)
    if r == 0:
        return {"rejections": 0, "replicates": 0, "rate": None, "low": None, "high": None}
    return {
        "rejections": k,
        "replicates": r,
        "rate": k / r,
        "low": lower(k, r),
        "high": upper(k, r),
    }


def _payloads(records: pd.DataFrame, group: str) -> list[dict[str, Any]]:
    return [json.loads(text) for text in records.loc[records["group"] == group, "payload"]]


def _member_rate(
    payloads: list[dict[str, Any]], key: str, name: str, level: float
) -> dict[str, Any]:
    """The rate below ``level``; a tested member with no p-value counts as below it, and the
    count of those is ``missing``."""
    hits = []
    missing = 0
    for p in payloads:
        member = p[key].get(name)
        if member is None or not member["tested"]:
            continue
        missing += member["p"] is None
        hits.append(member["p"] is None or member["p"] < level)
    return {**_rate(hits), "missing": missing}


def _names(payloads: list[dict[str, Any]], key: str) -> list[str]:
    return sorted({name for p in payloads for name in p.get(key, {})})


def _reference_gate(rate: dict[str, Any], level: float) -> bool:
    return (
        rate["replicates"] > 0
        and rate["high"] is not None
        and rate["high"] <= HIGH * level
        and rate["low"] >= LOW * level
    )


def _family_gate(rate: dict[str, Any], ceiling: float = FAMILY_CEILING) -> bool:
    return rate["replicates"] > 0 and rate["high"] <= ceiling


def summarize(records: pd.DataFrame) -> dict[str, Any]:
    """Every gate of P0-C, read by code, and the decision each one makes.

    A gate's ``role`` is ``"stop"`` or ``"candidate"``. A candidate gate decides whether a
    form ships; its failure is a decision (the fallback), not a failure of the pilot. A stop
    gate checks what ships whatever the decisions are; ``stop`` lists the stop gates that
    failed, and any one of them halts the declared study until the row finds the cause.
    """
    out: dict[str, Any] = {"gates": {}, "recorded": {}, "decisions": {}}
    gates, recorded, decisions = out["gates"], out["recorded"], out["decisions"]

    def gate(name: str, role: str, entry: dict[str, Any], passed: bool) -> bool:
        gates[name] = {**entry, "role": role, "pass": bool(passed)}
        return bool(passed)

    med = _payloads(records, "med-S")
    if med:
        compat = [n for n in _names(med, "members") if n.startswith("compatibility")]
        family = _rate([p["any"] for p in med])
        gate("med-S family-wise", "stop", family, _family_gate(family))
        verdicts = []
        for name in compat:
            rate = _member_rate(med, "members", name, REFERENCE_LEVEL)
            verdicts.append(
                gate(
                    f"med-S {name} at 0.0125",
                    "candidate",
                    rate,
                    _reference_gate(rate, REFERENCE_LEVEL),
                )
            )
        recorded["med-S members at the family level"] = {
            name: _rate(
                [
                    p["members"][name]["below_level"]
                    for p in med
                    if p["members"].get(name, {}).get("tested")
                ]
            )
            for name in _names(med, "members")
        }
        recorded["med-S family sizes"] = sorted({p["family"] for p in med})
        # P0-C's historical decision: the library no longer has the sandwich; the member was
        # retested as h calibration on the ratio redraw (Eric, 2026-12-09; declared-C 1.1).
        decisions["compatibility reference"] = (
            "chi_square_sandwich" if verdicts and all(verdicts) else "numbers only"
        )

    ties = _payloads(records, "cs-ties")
    if ties:
        family = _rate([p["any"] for p in ties])
        verdicts = [gate("cs-ties family-wise", "stop", family, _family_gate(family))]
        for name in _names(ties, "members"):
            rate = _member_rate(ties, "members", name, REFERENCE_LEVEL)
            if name.startswith("cumulative"):
                verdicts.append(
                    gate(
                        f"cs-ties {name} at 0.0125",
                        "stop",
                        rate,
                        _reference_gate(rate, REFERENCE_LEVEL),
                    )
                )
            else:
                recorded[f"cs-ties {name} at 0.0125"] = rate
        recorded["cs-ties pairs"] = _spread([p["pairs"] for p in ties])
        recorded["cs-ties weight p99"] = _spread([p["weight_p99"] for p in ties])

    heavy = _payloads(records, "cs-heavy")
    if heavy:
        level = ALPHA / CS_FAMILY
        recorded["cs-heavy family sizes"] = sorted({p["family"] for p in heavy})
        recorded["cs-heavy weight p99"] = _spread([p["weight_p99"] for p in heavy])
        recorded["cs-heavy pairs"] = _spread([p["pairs"] for p in heavy])
        recorded["cs-heavy max hazard"] = _spread([p.get("max_hazard") for p in heavy])
        forms: dict[str, list[bool]] = {}
        for form in ("endpoint", "exact"):
            family = _rate([p["any"][form] for p in heavy])
            if form == "endpoint":
                forms.setdefault(form, []).append(
                    gate("cs-heavy endpoint family-wise", "candidate", family, _family_gate(family))
                )
            else:
                recorded["cs-heavy exact family-wise"] = {**family, "pass": _family_gate(family)}
        for name in [n for n in _names(heavy, "endpoint") if n.startswith("cumulative")]:
            for form in ("endpoint", "exact"):
                rate = _member_rate(heavy, form, name, level)
                key = f"cs-heavy {name} {form} at {level:g}"
                if form == "endpoint":
                    forms["endpoint"].append(
                        gate(key, "candidate", rate, _reference_gate(rate, level))
                    )
                else:
                    recorded[key] = {**rate, "pass": _reference_gate(rate, level)}
            chosen = [p for p in heavy if p["endpoint"].get(name, {}).get("tested")]
            # As _member_rate: a tested member with no p-value counts as below the level.
            hits = [p["chi_square"][name] is None or p["chi_square"][name] < level for p in chosen]
            rate = {
                **_rate(hits),
                "missing": sum(p["chi_square"][name] is None for p in chosen),
            }
            forms.setdefault("chi_square", []).append(
                gate(
                    f"cs-heavy {name} chi_square at {level:g}",
                    "candidate",
                    rate,
                    _reference_gate(rate, level),
                )
            )
            pairs = [
                (p["exact"][name]["p"], p["endpoint"][name]["p"])
                for p in heavy
                if p["exact"].get(name, {}).get("tested")
                and p["exact"][name]["p"] is not None
                and p["endpoint"][name]["p"] is not None
            ]
            if pairs:
                exact_p, endpoint_p = np.array(pairs).T
                recorded[f"cs-heavy {name} endpoint against exact"] = {
                    "pairs": len(pairs),
                    "correlation": float(np.corrcoef(exact_p, endpoint_p)[0, 1]),
                    "median_difference": float(np.median(endpoint_p - exact_p)),
                    "q90_absolute_difference": float(np.quantile(abs(endpoint_p - exact_p), 0.9)),
                }
        if all(forms.get("endpoint", [False])):
            decisions["survival above the cap"] = "endpoint"
        elif all(forms.get("chi_square", [False])):
            decisions["survival above the cap"] = "chi_square"
        else:
            decisions["survival above the cap"] = "no_p_value"

    _band_gates(records, gate, recorded, decisions)

    cl = _payloads(records, "cl-ref")
    if cl:
        regimes = [
            r for p in cl for r in p["regimes"].values() if r.get("tested") and r.get("exact_q")
        ]
        cl_verdicts = {}
        for form in ("endpoint", "chi_square"):
            tails = [r[f"{form}_tail"] for r in regimes if r.get(f"{form}_tail") is not None]
            levels = [r["level"] for r in regimes if r.get(f"{form}_tail") is not None]
            entry: dict[str, Any] = {
                "regimes": len(tails),
                "tail": float(np.mean(tails)) if tails else None,
                "level": float(np.mean(levels)) if levels else None,
            }
            # The mean size under the exact null, against the tail gate's bounds at the mean
            # level (about 600 regimes of 30,000 draws: its Monte Carlo error is far inside).
            ratios_to_level = [t / lv for t, lv in zip(tails, levels, strict=True)]
            entry["size_ratio"] = _spread(ratios_to_level)
            entry["share_above"] = (
                float(np.mean([r > HIGH for r in ratios_to_level])) if tails else None
            )
            # The mean size within the tail gate's bounds, and at most CL_SHARE of the regimes
            # above HIGH times their level, so one bad regime cannot hide in the mean.
            passed = (
                bool(tails)
                and LOW * entry["level"] <= entry["tail"] <= HIGH * entry["level"]
                and entry["share_above"] <= CL_SHARE
            )
            cl_verdicts[form] = gate(
                f"cl-ref {form} size under the exact null", "candidate", entry, passed
            )
            ratios = [r[f"{form}_q"] / r["exact_q"] for r in regimes if r.get(f"{form}_q")]
            recorded[f"cl-ref {form} quantile ratio"] = _spread(ratios)
        for form in ("endpoint", "chi_square"):
            labels = sorted({k for p in cl for k in p["regimes"]})
            recorded[f"cl-ref {form} share above by regime"] = {
                label: float(
                    np.mean(
                        [
                            p["regimes"][label][f"{form}_tail"]
                            > HIGH * p["regimes"][label]["level"]
                            for p in cl
                            if p["regimes"].get(label, {}).get(f"{form}_tail") is not None
                        ]
                        or [math.nan]
                    )
                )
                for label in labels
            }
        recorded["cl-ref endpoint null mean ratio"] = _spread(
            [r["endpoint_mean"] / r["exact_mean"] for r in regimes if r.get("exact_mean")]
        )
        recorded["cl-ref families"] = sorted({p["family"] for p in cl})
        recorded["cl-ref max hazard"] = _spread(
            [r["max_hazard"] for p in cl for r in p["regimes"].values()]
        )
        recorded["cl-ref fit seconds"] = _spread([p["seconds_fit"] for p in cl])
        decisions["longitudinal above the cap"] = (
            "endpoint"
            if cl_verdicts["endpoint"]
            else "chi_square"
            if cl_verdicts["chi_square"]
            else "no_p_value"
        )

    timing = [p for g in ("time-2000", "time-10000") for p in _payloads(records, g)]
    if timing:
        recorded["timing"] = timing
        recorded["timing max hazard"] = _spread([p.get("max_hazard") for p in timing])
        recorded["share above the cap"] = {
            str(n): float(np.mean([p["above_cap"] for p in timing if p["n"] == n]))
            for n in sorted({p["n"] for p in timing})
        }
        sizes = sorted({p["family"] for p in timing})
        # cs-heavy's level 0.05 / CS_FAMILY rests on the learned fit's family size.
        gate("timing family size", "stop", {"sizes": sizes}, sizes == [TIMING_FAMILY])
    out["stop"] = [
        name for name, entry in gates.items() if entry["role"] == "stop" and not entry["pass"]
    ]
    return out


def _band_gates(
    records: pd.DataFrame, gate: Any, recorded: dict[str, Any], decisions: dict[str, Any]
) -> None:
    """The band gates. Each gated kind's family-wise rate is held to 1.5 times its Bonferroni
    share ``0.05 k / m`` (``k`` its tested rows, ``m`` the family, both per key, averaged). The
    stop gate then reads the family that ships, the confounding rows and the gated kinds'
    rows: per key, a finding when any of their stored p-values is below 0.05 over their count
    (a descriptive kind leaves the family, so the shipped level moves). The confounding kind
    (Part A's exact redraw, three rows) has no candidate gate of its own: its share's ceiling
    passes with probability about 0.79 at the share."""
    groups = {g: _payloads(records, g) for g in ("band-floor", "band-censor")}
    groups = {g: v for g, v in groups.items() if v}
    if not groups:
        return
    kinds = ("joint", "censoring")
    verdicts: dict[str, list[bool]] = {kind: [] for kind in kinds}
    for group, bands in groups.items():
        for kind in (*kinds, "confounding"):
            rate = _rate([p["any"][kind] for p in bands])
            share = float(np.mean([ALPHA * p["tested"][kind] / p["family"] for p in bands]))
            entry = {**rate, "share": share, "ceiling": HIGH * share}
            if kind == "confounding":
                recorded[f"{group} family-wise {kind}"] = {
                    **entry,
                    "pass": _family_gate(rate, HIGH * share),
                }
                continue
            verdicts[kind].append(
                gate(
                    f"{group} family-wise {kind}",
                    "candidate",
                    entry,
                    _family_gate(rate, HIGH * share),
                )
            )
        recorded[f"{group} family sizes"] = _spread([p["family"] for p in bands])
        recorded[f"{group} tested rows"] = {
            kind: _spread([p["tested"][kind] for p in bands])
            for kind in ("confounding", "joint", "censoring")
        }
        recorded[f"{group} rows"] = _row_rates(bands)
    gated = [kind for kind in kinds if all(verdicts[kind])]
    for kind in kinds:
        decisions[f"band form, {kind} rows"] = "gated" if kind in gated else "descriptive"
    shipped = ("confounding", *gated)
    for group, bands in groups.items():
        # The family that ships: the confounding rows and the gated kinds' rows, each read at
        # 0.05 over their count (a descriptive kind leaves the family).
        hits = []
        for p in bands:
            ps = [r["p"] for r in p["rows"] if r["diagnostic"] in shipped and r["p"] is not None]
            hits.append(bool(ps) and min(ps) < ALPHA / len(ps))
        rate = _rate(hits)
        gate(f"{group} family-wise shipped", "stop", rate, _family_gate(rate))


def _spread(values: Sequence[Any]) -> dict[str, Any]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return {"n": 0}
    q = np.quantile(finite, [0.0, 0.1, 0.5, 0.9, 1.0])
    return {"n": len(finite), "min": q[0], "q10": q[1], "median": q[2], "q90": q[3], "max": q[4]}


def _row_rates(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    """Each banded row's rate at 0.05 and at the family's level ``0.05 / m``."""
    out: dict[str, list[tuple[bool, bool]]] = {}
    for p in payloads:
        for row in p["rows"]:
            if not row["banded"] or row["p"] is None:
                continue
            key = f"{row['diagnostic']} | {row['exposure']} | {row['history']} | {row['covariate']}"
            out.setdefault(key, []).append((row["p"] < ALPHA, row["p"] < ALPHA / p["family"]))
    return {
        key: {
            "at 0.05": _rate([a for a, _ in hits]),
            "at the family level": _rate([b for _, b in hits]),
        }
        for key, hits in sorted(out.items())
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
    parser = argparse.ArgumentParser(prog="inverse_weight_calibration_families_pilot")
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
        records = pd.read_parquet(arguments.output / "p0c-records.parquet")
        summary = clean(summarize(records))
        text = json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n"
        (arguments.output / "p0c-summary.json").write_text(text, encoding="utf-8")
        sys.stdout.write(
            json.dumps({"decisions": summary["decisions"], "stop": summary["stop"]}) + "\n"
        )


if __name__ == "__main__":
    main()


__all__ = ["GROUPS", "PARTS", "chunks", "merge", "run", "shard_chunks", "summarize"]
