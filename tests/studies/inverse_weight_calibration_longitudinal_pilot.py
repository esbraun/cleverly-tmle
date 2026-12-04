r"""Pilot P0-B of X132 Part B (plan B section 5.2, plans repository), on its own seed stream.

P0-B gates the family-wise rate of the longitudinal inverse-weight family on oracle scores and
the cumulative member's rate at the family level, records each member's rate and the over-time
bands' per-row rates, fixes LB1's interaction and LB4's lagged coefficient on ladders, compares
per-node members with one member pooled over the nodes (5.2 (d)), and times the readings (5.2
(e)). Every key draws from :data:`PILOT_STREAM` (a smoke from :data:`SMOKE_STREAM`); no declared
group reads either.

===================  ======  ====================================================================
group                keys    what it reads
===================  ======  ====================================================================
``orc-LB0``          57,500  an oracle LTMLE fit (declared treatment and retention factors): on
``orc-LB3``          each    every key, the cumulative members at the learned fits' family
                             (:data:`LEARNED_FAMILY`, gate (ii)) and the weight's 99th percentile;
                             on the first :data:`FULL_KEYS`, also ``nuisance_models()``'s family:
                             each member's p-value, statistic and df, the family-wise finding
                             (gate (i)), the family size, the pooled form (d)
``orc-LB3s``         2,000   the full reading on steep scores, recorded
``orc-LB6``          2,000   the full reading with LB6's stochastic plan, recorded (policy size)
``bal-LB0``          500     an oracle fit's ``covariate_balance``: each banded row's p-value and
``bal-LB3``          each    finding, the family size, the reference, the timing
``bal-LB0-<n>``,     20      the same at ``n`` 1000 and 4000 on LB0 and at every ``n`` on LB1
``bal-LB1-<n>``      each    (5.2 (e): the over-time family size and the fallback share)
``fit-LB1-<d>-<n>``  300     cross-fitted main-terms GLM fits (5 folds) on LB1 at each rung ``d``
                     each    and ``n``: node 2's calibration slope and interval, each member's
                             p-value and finding, the pooled form; the rungs share their data
                             sets (common random numbers)
``fit-LB4-<c>-<n>``  300     the same on LB4 at each rung ``c``, with node 2's learner the
                     each    projection that omits ``L_1`` (:class:`~tests.studies.\
                             _inverse_weight_longitudinal_laws.LaggedProjection`)
``fit-LB5``          300     LB5 (retention reads ``A_t`` at -1.5) with the censoring learner
                     each    omitting ``A_t``: the cumulative members' detection
``fit-LB0-glm``      1,000   the same on LB0 (false alarm, the pooled form's size)
``fit-LB0-flex``     200     the same with a shallow regularized booster (information)
===================  ======  ====================================================================

LB5's competing factor and LB2 (IPSI) are read in the declared study only: the engine takes no
declared competing factor, so its size cannot be read on oracle scores here.

**Running.** ``python -m tests.studies.inverse_weight_calibration_longitudinal_pilot run
--output DIR --jobs J --part oracle|balance|fits [--shard i/k] [--count K --smoke]``. Each
group's keys are cut into chunks (:data:`CHUNK`); a finished chunk is written to ``DIR/chunks/``
atomically and a rerun into the same ``DIR`` skips it, so a stopped run resumes where it
stopped. ``merge --output OUT DIR1 ... DIRk`` joins every shard's chunks into
``OUT/p0b-records.parquet`` and refuses a missing or doubled chunk; ``summary --output OUT``
writes ``OUT/p0b-summary.json``, every gate read by code (:func:`summarize`).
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
from tests.studies import _inverse_weight_longitudinal_laws as laws

#: The root seed of P0-B's draws.
SEED: Final[int] = 2026120421
PILOT_STREAM: Final[str] = "x132-p0b"
SMOKE_STREAM: Final[str] = "x132-p0b-smoke"
#: The sample sizes of the engine ladders (5.2 (b)).
SIZES: Final[tuple[int, ...]] = (1000, 2000, 4000)
#: Folds of a cross-fitted engine fit.
FOLDS: Final[int] = 5
#: The family-wise error rate of the calibration family.
ALPHA: Final[float] = 0.05
#: The calibration family of a learned fit of these laws: 12 slopes and 11 members. Gate (ii)
#: reads the cumulative members at ``0.05 / LEARNED_FAMILY``, the tail a learned fit decides in
#: (an oracle fit's family has the 11 members alone); the fit groups record their family, and
#: the summary checks it.
LEARNED_FAMILY: Final[int] = 23
#: Oracle keys that also read the full family (gate (i), R = 10,000, plan 5.2).
FULL_KEYS: Final[int] = 10_000
#: Oracle keys per gated law: 2,500 per member of the learned family, so that each cumulative
#: gate's expected count is 125 and the six gates (two family-wise, four cumulative) pass
#: together with probability about 0.98.
ORACLE_KEYS: Final[int] = 2_500 * LEARNED_FAMILY
#: Keys of each extra balance cell of 5.2 (e).
BALANCE_EXTRA: Final[int] = 20


@dataclass(frozen=True)
class PilotGroup:
    """One pilot group: its name (which labels its seeds), kind, law, rung, ``n`` and keys."""

    name: str
    kind: str
    law: str
    keys: int
    value: float | None = None
    n: int = laws.N
    learner: str = "glm"
    #: The label the data seeds read; rungs of one ladder share it (common random numbers).
    seed_label: str | None = None
    #: Keys that read the full family (oracle groups).
    full: int = 0

    @property
    def seeds(self) -> str:
        return self.name if self.seed_label is None else self.seed_label


def _groups() -> dict[str, PilotGroup]:
    out = [
        PilotGroup("orc-LB0", "oracle", "LB0", ORACLE_KEYS, full=FULL_KEYS),
        PilotGroup("orc-LB3", "oracle", "LB3", ORACLE_KEYS, full=FULL_KEYS),
        PilotGroup("orc-LB3s", "oracle", "LB3s", 2_000, full=2_000),
        PilotGroup("orc-LB6", "oracle", "LB6", 2_000, full=2_000),
        PilotGroup("bal-LB0", "balance", "LB0", 500),
        PilotGroup("bal-LB3", "balance", "LB3", 500),
        *(
            PilotGroup(f"bal-LB0-{n}", "balance", "LB0", BALANCE_EXTRA, n=n)
            for n in SIZES
            if n != laws.N
        ),
        *(
            PilotGroup(f"bal-LB1-{n}", "balance", "LB1", BALANCE_EXTRA, laws.LB1_LADDER[0], n)
            for n in SIZES
        ),
        *(
            PilotGroup(f"fit-LB1-{d:g}-{n}", "fit", "LB1", 300, d, n, seed_label=f"fit-LB1-{n}")
            for d in laws.LB1_LADDER
            for n in SIZES
        ),
        *(
            PilotGroup(f"fit-LB4-{c:g}-{n}", "fit", "LB4", 300, c, n, "projection", f"fit-LB4-{n}")
            for c in laws.LB4_LADDER
            for n in SIZES
        ),
        PilotGroup("fit-LB5", "fit", "LB5", 300, learner="omit"),
        PilotGroup("fit-LB0-glm", "fit", "LB0", 1_000),
        PilotGroup("fit-LB0-flex", "fit", "LB0", 200, learner="flex"),
    ]
    return {group.name: group for group in out}


GROUPS: Final[Mapping[str, PilotGroup]] = _groups()
PARTS: Final[Mapping[str, tuple[str, ...]]] = {
    "oracle": tuple(g for g, v in GROUPS.items() if v.kind == "oracle"),
    "balance": tuple(g for g, v in GROUPS.items() if v.kind == "balance"),
    "fits": tuple(g for g, v in GROUPS.items() if v.kind == "fit"),
}
CHUNK: Final[Mapping[str, int]] = {"oracle": 100, "balance": 5, "fit": 10}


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
    """The fit's ``random_state`` (its folds and its redraws), a separate 32-bit stream."""
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(_digest("fit", stream, group, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


# ---- the fits -----------------------------------------------------------------------------------


def _learners(kind: str) -> dict[str, Any]:
    from sklearn.linear_model import LinearRegression

    from cleverly.learners import GLM

    if kind == "flex":
        from sklearn.ensemble import HistGradientBoostingClassifier

        # A shallow regularized booster: a bare one is miscalibrated below 10,000 rows
        # (guide/studies.md), and the cell would read only that.
        classifier: Any = HistGradientBoostingClassifier(
            max_depth=2,
            learning_rate=0.05,
            min_samples_leaf=50,
            max_iter=300,
            early_stopping=True,
            random_state=0,
        )
    else:
        classifier = GLM(family="binomial")
    treatment = laws.LaggedProjection() if kind == "projection" else classifier
    censoring = laws.OmitTreatment() if kind == "omit" else classifier
    return {
        "outcome_learner": LinearRegression(),
        "treatment_learner": treatment,
        "censoring_learner": censoring,
    }


def _draw(spec: PilotGroup, index: int, stream: str) -> tuple[pd.DataFrame, Any, Any]:
    return laws.simulate(
        laws.law(spec.law, spec.value), spec.n, sample_seed(stream, spec.seeds, index)
    )


def _fit(
    spec: PilotGroup,
    index: int,
    stream: str,
    *,
    oracle: bool,
    drawn: tuple[pd.DataFrame, Any, Any] | None = None,
) -> Any:
    from cleverly.longitudinal import LTMLE

    frame, g, r = _draw(spec, index, stream) if drawn is None else drawn
    declared = {"treatment_probabilities": g, "censoring_probabilities": r} if oracle else {}
    estimator = LTMLE(
        laws.regimens(spec.law),
        **_learners(spec.learner),
        n_folds=1 if oracle else FOLDS,
        g_bounds=laws.G_BOUNDS,
        q_bounds=None if oracle else laws.Q_BOUNDS,
        random_state=fit_seed(stream, spec.seeds, index),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(frame, **laws.COLUMNS, **declared)


def _members(reading: Any) -> dict[str, Any]:
    alpha = ALPHA / max(int(reading.family_size), 1)
    out = {}
    for test in reading.tests:
        p = float(test.p_value)
        out[test.name] = {
            "p": p if math.isfinite(p) else None,
            "tested": bool(test.tested),
            "finding": bool(test.tested and math.isfinite(p) and p < alpha),
            "mechanism": str(test.mechanism),
            "statistic": float(test.statistic) if math.isfinite(test.statistic) else None,
            "df": int(test.df),
        }
    return out


def pooled(result: Any, family: int, seed: int) -> dict[str, Any]:
    """5.2 (d): one treatment member per regimen pooled over the nodes, at the pooled family.

    The pooled member stacks each node's follower rows of the regimen (indicator of the
    regimen's arm, the fitted score of that arm) into one Part A member; its family replaces the
    per-node treatment members by one per regimen.
    """
    from cleverly.validation import _weight_calibration as iw
    from cleverly.validation import _weight_longitudinal as weights

    data = result.data
    scores = weights._Scores(result)
    obs = np.asarray(data.weights, dtype=float)
    plans = weights._plans(result)
    per_node = 0
    built = []
    for plan in plans:
        masks = plan.masks(data)
        d_parts, s_parts, w_parts = [], [], []
        for t in range(1, int(data.n_times) + 1):
            rows = np.asarray(masks.at_risk(t), dtype=bool) & (obs > 0)
            codes = np.nan_to_num(data.node_codes(t), nan=-1.0)
            arm = float(plan.arm(t)[0]) if np.ndim(plan.arm(t)) else float(plan.arm(t))
            score = scores.arm(t, plan.label)
            d_parts.append((codes == arm).astype(float)[rows])
            s_parts.append(np.asarray(score, dtype=float)[rows])
            w_parts.append(obs[rows])
            per_node += 1
        built.append(
            (plan.label, np.concatenate(d_parts), np.concatenate(s_parts), np.concatenate(w_parts))
        )
    pooled_family = family - per_node + len(built)
    out: dict[str, Any] = {"family": pooled_family}
    for label, d, s, w in built:
        test = iw.member(
            f"pooled ({label})", "propensity", label, "estimated", d, s, w, None,
            bound=laws.G_BOUNDS, clipped=np.zeros(d.size, dtype=bool), family=pooled_family,
            seed=seed,
        )  # fmt: skip
        p = float(test.p_value)
        out[label] = {"p": p if math.isfinite(p) else None, "tested": bool(test.tested)}
    return out


def cumulative_at(result: Any, family: int) -> dict[str, Any]:
    """Each cumulative member of ``result`` built as in a family of ``family`` members: its
    redraws and level are a learned fit's (gate (ii)), its statistic the fit's own."""
    from cleverly.utils.random import resolve_assessment_seed
    from cleverly.validation import _weight_longitudinal as weights

    collected = weights._collect(result, floor=weights.IW_FLOOR, prefix="")
    eligible = [spec.build(name, {"statistics": False}) for name, spec in collected.named]
    work_rows = sum(
        sum(group.n for group in test.groups)
        for test in eligible
        if test.groups and test.omission != weights.IW_FEW_CLUSTERS
    )
    reference, chosen = weights.draw_plan(family, work_rows, None, clustered=False)
    options = {
        "family": family,
        "draws": None,
        "seed": resolve_assessment_seed(result, None),
        "work_rows": work_rows,
    }
    out: dict[str, Any] = {"reference": reference, "draws": chosen}
    for name, spec in collected.named:
        if spec.key[0] != "cumulative":
            continue
        test = spec.build(name, dict(options))
        p = float(test.p_value)
        out[name] = {"p": p if math.isfinite(p) else None, "tested": bool(test.tested)}
    return out


def oracle_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    started = time.perf_counter()
    frame, g, r = drawn = _draw(spec, index, stream)
    result = _fit(spec, index, stream, oracle=True, drawn=drawn)
    fitted = time.perf_counter()
    learned = cumulative_at(result, LEARNED_FAMILY)
    cumulated = time.perf_counter()
    payload: dict[str, Any] = {
        "learned": learned,
        "weight_p99": laws.weight_p99(g, r, frame),
        "seconds_fit": fitted - started,
        "seconds_cumulative": cumulated - fitted,
        "full": index < spec.full,
    }
    if index < spec.full:
        reading = result.diagnostics.nuisance_models().weight_calibration
        read = time.perf_counter()
        members = _members(reading)
        payload.update(
            family=int(reading.family_size),
            reference=reading.reference,
            draws=reading.draws,
            members=members,
            any=any(m["finding"] for m in members.values()),
            pooled=pooled(result, int(reading.family_size), fit_seed(stream, spec.seeds, index)),
            seconds_reading=read - cumulated,
        )
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


def balance_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    from cleverly.sensitivity import covariate_balance

    result = _fit(spec, index, stream, oracle=True)
    started = time.perf_counter()
    table = covariate_balance(result)
    seconds = time.perf_counter() - started
    rows = [
        {
            "diagnostic": row.diagnostic,
            "exposure": row.exposure,
            "history": row.history,
            "covariate": row.covariate,
            "p": row.smd_weighted_p if math.isfinite(row.smd_weighted_p) else None,
            "finding": bool(row.finding),
        }
        for row in table.rows
        if math.isfinite(row.smd_null_low)
    ]
    payload = {
        "n": spec.n,
        "family": int(table.family_size),
        "reference": table.reference,
        "draws": table.draws,
        "rows": rows,
        "any": bool(table.findings),
        "seconds": seconds,
    }
    return {"payload": json.dumps(payload, sort_keys=True)}


def fit_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    started = time.perf_counter()
    result = _fit(spec, index, stream, oracle=False)
    fitted = time.perf_counter()
    # nuisance_models() first: learners() then reads its cached reading, so the two timings
    # split the inverse-weight family from the slopes.
    reading = result.diagnostics.nuisance_models().weight_calibration
    modelled = time.perf_counter()
    report = result.diagnostics.learners(
        checks=("calibration",), random_state=fit_seed(stream, spec.seeds, index)
    )
    read = time.perf_counter()
    (check,) = [c for c in report.checks if c.name == "calibration"]
    values = {k: float(v) for k, v in dict(check.values).items()}
    members = _members(reading)
    family = int(values["family_size"])
    slopes = {
        k[: -len("_slope")]: {"slope": v, "se": values.get(f"{k}_se")}
        for k, v in values.items()
        if k.endswith("_slope")
    }
    payload = {
        "family": family,
        "members": members,
        "slopes": slopes,
        "flagged": check.flagged,
        "any_member": any(m["finding"] for m in members.values()),
        "pooled": pooled(result, family, fit_seed(stream, spec.seeds, index)),
        "seconds_fit": fitted - started,
        "seconds_reading": read - modelled,
        "seconds_nuisance_models": modelled - fitted,
    }
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


# ---- chunks and the run -------------------------------------------------------------------------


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


def run_chunk(chunk: tuple[str, int, int], stream: str) -> pd.DataFrame:
    """Every record of one chunk."""
    from threadpoolctl import threadpool_limits

    group, first, stop = chunk
    spec = GROUPS[group]
    reader = {"oracle": oracle_record, "balance": balance_record, "fit": fit_record}[spec.kind]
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
    _write(frame, output / "p0b-records.parquet")
    return frame


# ---- the summary: every gate read by code -------------------------------------------------------

#: Gate (i): the family-wise rate's 99% upper bound.
FAMILY_CEILING: Final[float] = 0.075
#: Gate (ii): the cumulative member's bounds, as multiples of ``alpha' = 0.05 / m``.
CUMULATIVE_HIGH: Final[float] = 1.5
CUMULATIVE_LOW: Final[float] = 0.4
#: LB4's target power for the cumulative member at the declared ``n`` (5.1).
LB4_POWER: Final[float] = 0.80
#: LB1: the share of fits whose node-2 slope interval holds 1, for a rung to qualify.
LB1_SLOPE_SHARE: Final[float] = 0.90
#: (d): the pooled form ships only if it detects this much more often on both laws.
POOLED_GAIN: Final[float] = 0.10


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


def _member_rates(payloads: list[dict[str, Any]], level: float | None = None) -> dict[str, Any]:
    names = sorted({name for p in payloads for name in p["members"]})
    out = {}
    for name in names:
        values = [p["members"].get(name) for p in payloads]
        hits = []
        for value, p in zip(values, payloads, strict=True):
            if value is None or not value["tested"]:
                continue
            cut = level if level is not None else ALPHA / p["family"]
            hits.append(value["p"] is None or value["p"] < cut)
        out[name] = _rate(hits)
    return out


def _learned_rates(payloads: list[dict[str, Any]], level: float) -> dict[str, Any]:
    names = sorted({k for p in payloads for k in p["learned"] if k.startswith("cumulative")})
    out = {}
    for name in names:
        hits = [
            p["learned"][name]["p"] is None or p["learned"][name]["p"] < level
            for p in payloads
            if p["learned"].get(name, {}).get("tested")
        ]
        out[name] = _rate(hits)
    return out


def _quantile_summary(values: Sequence[float]) -> dict[str, Any]:
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return {"n": 0}
    q = np.quantile(finite, [0.1, 0.5, 0.9])
    return {"n": len(finite), "q10": float(q[0]), "median": float(q[1]), "q90": float(q[2])}


#: The oracle groups the gates read; the others are recorded.
GATED: Final[tuple[str, ...]] = ("orc-LB0", "orc-LB3")


def gate_oracle(records: pd.DataFrame, group: str) -> dict[str, Any]:
    """Gate (i) on the full keys, gate (ii) on every key at the learned family's level; on a
    recorded group (not in :data:`GATED`) the same rates with no verdict."""
    payloads = _payloads(records, group)
    if not payloads:
        return {"available": False}
    full = [p for p in payloads if p["full"]]
    families = sorted({p["family"] for p in full})
    any_rate = _rate([p["any"] for p in full])
    alpha_prime = ALPHA / LEARNED_FAMILY
    cumulative = _learned_rates(payloads, alpha_prime)
    cumulative_pass = all(
        r["replicates"] >= 2000 * LEARNED_FAMILY
        and r["high"] <= CUMULATIVE_HIGH * alpha_prime
        and r["low"] >= CUMULATIVE_LOW * alpha_prime
        for r in cumulative.values()
    )
    family_wise_pass = bool(any_rate["high"] is not None and any_rate["high"] <= FAMILY_CEILING)
    gated = group in GATED
    return {
        "available": True,
        "gated": gated,
        "families": families,
        "learned_family": LEARNED_FAMILY,
        "learned_references": sorted({str(p["learned"]["reference"]) for p in payloads}),
        "family_wise": any_rate,
        "family_wise_pass": family_wise_pass if gated else None,
        "cumulative": cumulative,
        "cumulative_pass": bool(cumulative and cumulative_pass) if gated else None,
        # 5.2 (a): what ships as numbers only when a gate fails, read by code.
        "numbers_only": {
            "cumulative": not (cumulative and cumulative_pass),
            "inverse_weight_members": not family_wise_pass,
        }
        if gated
        else None,
        "cumulative_at_oracle_family": {
            name: rate
            for name, rate in _member_rates(full).items()
            if name.startswith("cumulative")
        },
        "members_at_alpha": _member_rates(full, ALPHA),
        "members_at_family": _member_rates(full),
        "pooled_at_family": _pooled_rates(full),
        "weight_p99": _quantile_summary([p["weight_p99"] for p in payloads]),
        "seconds_fit": float(np.median([p["seconds_fit"] for p in payloads])),
        "seconds_cumulative": float(np.median([p["seconds_cumulative"] for p in payloads])),
        "seconds_reading": float(np.median([p["seconds_reading"] for p in full])) if full else None,
    }


def balance_summary(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    """A balance cell: family-wise rate, family sizes, references, timing and per-row rates."""
    rows: dict[str, list[bool]] = {}
    for p in payloads:
        cut = ALPHA / max(int(p["family"]), 1)
        for row in p["rows"]:
            name = f"{row['diagnostic']} {row['exposure']} {row['covariate']} {row['history']}"
            rows.setdefault(name, []).append(row["p"] is not None and row["p"] < cut)
    per_row = {name: _rate(hits) for name, hits in sorted(rows.items())}
    rates = [r["rate"] for r in per_row.values() if r["rate"] is not None]
    return {
        "family_wise": _rate([p["any"] for p in payloads]),
        "families": sorted({p["family"] for p in payloads}),
        "references": sorted({str(p["reference"]) for p in payloads}),
        "fallback_share": float(np.mean([p["reference"] != "randomization" for p in payloads])),
        "seconds": float(np.median([p["seconds"] for p in payloads])),
        "per_row": per_row,
        "per_row_largest": max(rates) if rates else None,
    }


def _pooled_rates(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    labels = sorted({k for p in payloads for k in p["pooled"] if k != "family"})
    out = {}
    for label in labels:
        hits = [
            p["pooled"][label]["p"] is None
            or p["pooled"][label]["p"] < ALPHA / p["pooled"]["family"]
            for p in payloads
            if p["pooled"].get(label, {}).get("tested")
        ]
        out[label] = _rate(hits)
    return out


def _treatment_detection(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    """Per fit: any per-node treatment finding, against any pooled finding."""
    per_node = [
        any(m["finding"] for name, m in p["members"].items() if name.startswith("treatment["))
        for p in payloads
    ]
    pooled_hits = [
        any(
            v.get("tested") and (v["p"] is None or v["p"] < ALPHA / p["pooled"]["family"])
            for k, v in p["pooled"].items()
            if k != "family"
        )
        for p in payloads
    ]
    return {"per_node": _rate(per_node), "pooled": _rate(pooled_hits)}


def ladder(records: pd.DataFrame, law: str, rungs: Sequence[float]) -> dict[str, Any]:
    out = {}
    for value in rungs:
        for n in SIZES:
            payloads = _payloads(records, f"fit-{law}-{value:g}-{n}")
            if not payloads:
                continue
            slope_in = []
            for p in payloads:
                (key,) = [k for k in p["slopes"] if k.startswith("treatment[t=2]")] or [None]
                if key is None:
                    continue
                s, se, family = p["slopes"][key]["slope"], p["slopes"][key]["se"], p["family"]
                from scipy.stats import norm

                half = norm.ppf(1 - ALPHA / (2 * family)) * (se or float("nan"))
                slope_in.append(abs(s - 1.0) <= half)
            out[f"{value:g}-{n}"] = {
                "slope_holds_one": _rate(slope_in),
                "members": _member_rates(payloads),
                "cumulative_any": _rate(
                    [
                        any(
                            m["finding"]
                            for k, m in p["members"].items()
                            if k.startswith("cumulative")
                        )
                        for p in payloads
                    ]
                ),
                "treatment": _treatment_detection(payloads),
                "family": sorted({p["family"] for p in payloads}),
                "seconds_fit": float(np.median([p["seconds_fit"] for p in payloads])),
                "seconds_reading": float(np.median([p["seconds_reading"] for p in payloads])),
            }
    return out


def summarize(records: pd.DataFrame) -> dict[str, Any]:
    """Every gate and decision of P0-B, read by code."""
    oracle = {g: gate_oracle(records, g) for g in PARTS["oracle"]}
    balance = {}
    for group in PARTS["balance"]:
        payloads = _payloads(records, group)
        if payloads:
            balance[group] = balance_summary(payloads)
    lb1 = ladder(records, "LB1", laws.LB1_LADDER)
    lb4 = ladder(records, "LB4", laws.LB4_LADDER)
    glm = _payloads(records, "fit-LB0-glm")
    flex = _payloads(records, "fit-LB0-flex")
    lb5 = _payloads(records, "fit-LB5")
    fit_families = sorted({p["family"] for g in PARTS["fits"] for p in _payloads(records, g)})

    def chosen_lb1() -> float | None:
        best = None
        for value in laws.LB1_LADDER:
            cell = lb1.get(f"{value:g}-{laws.N}")
            if cell is None or (cell["slope_holds_one"]["rate"] or 0.0) < LB1_SLOPE_SHARE:
                continue
            power = cell["cumulative_any"]["rate"] or 0.0
            if best is None or power > best[1]:
                best = (value, power)
        return None if best is None else best[0]

    def chosen_lb4() -> float | None:
        for value in sorted(laws.LB4_LADDER, key=abs):
            cell = lb4.get(f"{value:g}-{laws.N}")
            if cell is not None and (cell["cumulative_any"]["rate"] or 0.0) >= LB4_POWER:
                return value
        return None

    pooled_choice = None
    d, c = chosen_lb1(), chosen_lb4()
    if d is not None and c is not None and glm:
        size = _treatment_detection(glm)
        gains = [
            lb1[f"{d:g}-{laws.N}"]["treatment"],
            lb4[f"{c:g}-{laws.N}"]["treatment"],
        ]
        pooled_ok = (size["pooled"]["high"] or 1.0) <= FAMILY_CEILING and all(
            (g["pooled"]["rate"] or 0.0) >= (g["per_node"]["rate"] or 0.0) + POOLED_GAIN
            for g in gains
        )
        pooled_choice = "pooled" if pooled_ok else "per_node"
    stop = [
        name
        for name in GATED
        if oracle[name].get("available")
        and not (oracle[name]["family_wise_pass"] and oracle[name]["cumulative_pass"])
    ]
    if fit_families not in ([], [LEARNED_FAMILY]):
        # Gate (ii) read the cumulative members at the wrong family: its verdict does not hold.
        stop.append(f"learned family {fit_families} is not {LEARNED_FAMILY}")
    return {
        "oracle": oracle,
        "balance": balance,
        "lb1": lb1,
        "lb4": lb4,
        "glm": {
            "members": _member_rates(glm),
            "any_member": _rate([p["any_member"] for p in glm]),
            "treatment": _treatment_detection(glm),
        }
        if glm
        else None,
        "flex": {
            "members": _member_rates(flex),
            "any_member": _rate([p["any_member"] for p in flex]),
        }
        if flex
        else None,
        "lb5": {
            "members": _member_rates(lb5),
            "cumulative_any": _rate(
                [
                    any(m["finding"] for k, m in p["members"].items() if k.startswith("cumulative"))
                    for p in lb5
                ]
            ),
            "censoring_any": _rate(
                [
                    any(m["finding"] for k, m in p["members"].items() if k.startswith("censoring"))
                    for p in lb5
                ]
            ),
        }
        if lb5
        else None,
        # Gate (ii) reads LEARNED_FAMILY; the learned fits' own families, which should equal it.
        "fit_families": fit_families,
        "learned_family_holds": fit_families in ([], [LEARNED_FAMILY]),
        "decisions": {"lb1_interaction": d, "lb4_lagged": c, "members": pooled_choice},
        "stop": stop,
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
    parser = argparse.ArgumentParser(prog="inverse_weight_calibration_longitudinal_pilot")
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
        records = pd.read_parquet(arguments.output / "p0b-records.parquet")
        summary = clean(summarize(records))
        text = json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n"
        (arguments.output / "p0b-summary.json").write_text(text, encoding="utf-8")
        sys.stdout.write(
            json.dumps({"decisions": summary["decisions"], "stop": summary["stop"]}) + "\n"
        )


if __name__ == "__main__":
    main()


__all__ = ["GROUPS", "PARTS", "chunks", "merge", "run", "shard_chunks", "summarize"]
