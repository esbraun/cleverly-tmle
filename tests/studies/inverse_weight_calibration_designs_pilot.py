r"""Design pilot P0-C of X132 Part C (plan C sections 2.6 and 5.2, plans repository).

The design members and balance bands ship descriptive (``_REPLICATE_FORM``,
``_TWO_PHASE_FORM``, ``_CASE_CONTROL_FORM`` and ``DESIGN_BAND_FORMS``) until this pilot
measures their size at the truth. Every key draws from :data:`PILOT_STREAM` (a smoke from
:data:`SMOKE_STREAM`), apart from the families pilot's streams; no declared group reads either.

================  ======  =========================================================================
group             keys    what it reads
================  ======  =========================================================================
``rep-jkn``       10,000  a stratified cluster sample (30 strata of 2 PSUs, JKn replicates,
                          ``nu = 30``) at the true score: both arms' members at the default floor
                          and at floor 40 (``F(G, nu - G + 1)``), and the ``t(nu)`` bands
``rep-boot``      10,000  the same with 30 strata of 3 PSUs and 200 Rao-Wu bootstrap replicates
                          (``nu = 60``)
``rep-brr``       10,000  the same with 16 strata of 2 PSUs and BRR replicates (``nu = 16``)
``cc-unmatched``  10,000  an unmatched case-control sample (1,000 cases, 1,000 controls, the
                          prevalence known) at the true propensity: both arms' members by the
                          bootstrap-t and by the stratified sandwich, and the sandwich bands
``cc-estimated``  10,000  the same with the prevalence estimated from an outside sample of
                          5,000 (its standard error declared)
``cc-matched``    10,000  500 sets of one case and three controls matched on ``W1``
``tp``            10,000  a cross-fitted two-phase fit (``n = 4000``, correct learners): every
                          member's augmented chi-square p-value and the bands' p-values
================  ======  =========================================================================

**Gates.** :func:`summarize` reads every gate. A *candidate* gate decides whether a form ships:
each member form's reference gate (its rate below 0.0125 within 0.4 and 1.5 times the level,
99% Clopper-Pearson, for every member of every group of its design) and family-wise gate (any
member below 0.05 over the family, 99% upper bound at most 0.075), and each design band's
family-wise gate (any row below 0.05 over the family, the same ceiling). Its failure selects the
declared fallback of plan C section 2.6: replicate, ``F`` at the default floor, else ``F`` at
floor 40, else numbers only; case-control, the bootstrap-t, else the sandwich, else numbers
only; two-phase, the augmented chi-square, else numbers only. A *stop* gate checks the pilot
itself: every design's members are tested in at least 99% of keys, and every replicate key
reads its design's degrees of freedom. ``stop`` lists the stop gates that failed.

**Running.** ``python -m tests.studies.inverse_weight_calibration_designs_pilot run --output
DIR --jobs J --part replicate|case_control|two_phase [--shard i/k] [--count K --smoke]``,
``merge --output OUT DIR1 ... DIRk`` and ``summary --output OUT``, as the families pilot
(:mod:`tests.studies.inverse_weight_calibration_families_pilot`): chunks are written
atomically, a rerun skips finished ones, and the merge refuses a missing or doubled chunk.
"""

from __future__ import annotations

import argparse
import json
import math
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

from tests.studies import _inverse_weight_designs_laws as laws
from tests.studies.inverse_weight_calibration_families_pilot import (
    ALPHA,
    FAMILY_CEILING,
    REFERENCE_LEVEL,
    _family_gate,
    _payloads,
    _rate,
    _reference_gate,
    _shard,
    _spread,
    _write,
    clean,
    fit_seed,
    sample_seed,
)

PILOT_STREAM: Final[str] = "x132-p0c-designs"
SMOKE_STREAM: Final[str] = "x132-p0c-designs-smoke"
#: The floor of the replicate member's fallback form.
REPLICATE_FALLBACK_FLOOR: Final[float] = 40.0
#: The share of keys whose members must be tested.
TESTED_SHARE: Final[float] = 0.99
#: The two-phase cohort's size.
TWO_PHASE_N: Final[int] = 4_000


@dataclass(frozen=True)
class PilotGroup:
    """One pilot group: its name (which labels its seeds and its law), kind and keys."""

    name: str
    kind: str
    keys: int


def _groups() -> dict[str, PilotGroup]:
    out = [
        *(PilotGroup(name, "replicate", 10_000) for name in laws.REPLICATE_LAWS),
        *(
            PilotGroup(name, "case_control", 10_000)
            for name in ("cc-unmatched", "cc-estimated", "cc-matched")
        ),
        PilotGroup("tp", "two_phase", 10_000),
    ]
    return {group.name: group for group in out}


GROUPS: Final[Mapping[str, PilotGroup]] = _groups()
PARTS: Final[Mapping[str, tuple[str, ...]]] = {
    kind: tuple(g for g, v in GROUPS.items() if v.kind == kind)
    for kind in ("replicate", "case_control", "two_phase")
}
CHUNK: Final[Mapping[str, int]] = {"replicate": 50, "case_control": 25, "two_phase": 10}


# ---- the records --------------------------------------------------------------------------------


def _test(test: Any) -> dict[str, Any]:
    p = float(test.p_value)
    return {
        "p": p if math.isfinite(p) else None,
        "tested": bool(test.tested),
        "reference": test.reference,
        "statistic": float(test.statistic) if math.isfinite(test.statistic) else None,
        "df": int(test.df),
        "design_df": None if test.design_df is None else int(test.design_df),
        "groups": len(test.groups),
        "omission": test.omission,
    }


def _arms(
    indicator: np.ndarray, score: np.ndarray, weights: np.ndarray, **kwargs: Any
) -> dict[str, Any]:
    """Both arms' members of a binary propensity, the family of two."""
    from cleverly.validation import _weight_calibration as wc

    out = {}
    for level, d, s in (("1", indicator, score), ("0", 1.0 - indicator, 1.0 - score)):
        name = f"propensity[{level}]"
        test = wc.member(
            name,
            "propensity",
            level,
            "declared",
            d,
            s,
            weights,
            None,
            bound=(0.0, 1.0),
            clipped=np.zeros(d.size, dtype=bool),
            family=2,
            **kwargs,
        )
        out[name] = _test(test)
    return out


def _bands(
    a: np.ndarray, g: np.ndarray, weights: np.ndarray, matrix: np.ndarray, **design: Any
) -> dict[str, Any]:
    from cleverly.sensitivity import _balance_bands as bb

    score = np.column_stack([1.0 - g, g])
    lay = bb.layout(score, score, weights, matrix, (bb.Contrast(1, (0,), None, (0, 1)),))
    treatment = a.astype(np.int64)
    observed = bb.smd(lay, treatment)[0]
    bands = bb.compute_bands(
        lay,
        treatment,
        observed,
        cluster=None,
        draws=None,
        seed_of=lambda: 0,
        design=bb.BandDesign(**design),
    )
    return {
        "p": [float(p) if math.isfinite(p) else None for p in bands.p],
        "family": int(bands.family),
        "reference": bands.reference,
        "df": None if bands.df is None else int(bands.df),
        "not_psd": len(bands.not_psd),
        "not_finite": len(bands.not_finite),
    }


def replicate_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    drawn = laws.replicate_draw(spec.name, sample_seed(stream, spec.name, index))
    a, g, w, rw = drawn["A"], drawn["g"], drawn["weights"], drawn["replicates"]
    payload = {
        "nu": drawn["nu"],
        "n": int(a.size),
        "forms": {
            "default": _arms(a, g, w, replicates=rw),
            "floor-40": _arms(a, g, w, replicates=rw, floor=REPLICATE_FALLBACK_FLOOR),
        },
        "bands": _bands(a, g, w, drawn["matrix"], replicates=rw),
    }
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


def case_control_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    from cleverly.validation import _weight_calibration as wc

    drawn = laws.case_control_draw(spec.name, sample_seed(stream, spec.name, index))
    seed = fit_seed(stream, spec.name, index)
    a, w = drawn["A"], drawn["weights"]
    e = np.asarray(laws.cc_propensity(drawn["W1"], drawn["W2"]), dtype=float)

    def design(method: str) -> Any:
        return wc.CaseControlDesign(
            case=drawn["case"],
            sets=drawn["sets"],
            prevalence=drawn["prevalence"],
            prevalence_se=drawn["se"],
            method=method,  # type: ignore[arg-type]
        )

    matrix = np.column_stack([drawn["W1"], drawn["W2"]])
    payload = {
        "n": int(a.size),
        "forms": {
            "bootstrap": _arms(a, e, w, case_control=design("bootstrap"), seed=seed),
            "sandwich": _arms(a, e, w, case_control=design("sandwich")),
        },
        "bands": _bands(a, e, w, matrix, case_control=design("sandwich")),
    }
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


def two_phase_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.estimators import TMLE
    from cleverly.sensitivity import covariate_balance
    from cleverly.validation import inverse_weight_calibration

    seed = fit_seed(stream, spec.name, index)
    frame = laws.two_phase_draw(TWO_PHASE_N, sample_seed(stream, spec.name, index))
    estimator = TMLE(
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        sampling_learner=LogisticRegression(max_iter=1000),
        phase_one_learner=LinearRegression(),
        cross_fit=True,
        n_folds=3,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = estimator.fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            phase_two="C",
            phase_one=["W1", "Y"],
        ).single()
        reading = inverse_weight_calibration(result, random_state=seed)
        table = covariate_balance(result)
    payload = {
        "n": TWO_PHASE_N,
        "forms": {"augmented": {t.name: _test(t) for t in reading.tests}},
        "family": int(reading.family_size),
        "bands": {
            "p": [
                float(r.smd_weighted_p) if math.isfinite(r.smd_weighted_p) else None
                for r in table.rows
            ],
            "family": int(table.family_size),
            "reference": table.reference,
            "df": None if table.df is None else int(table.df),
        },
    }
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


READERS: Final = {
    "replicate": replicate_record,
    "case_control": case_control_record,
    "two_phase": two_phase_record,
}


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
    _write(frame, output / "p0c-designs-records.parquet")
    return frame


# ---- the summary: every gate read by code -------------------------------------------------------

#: Each design's member forms in fallback order, the last one shipping numbers only.
FORMS: Final[Mapping[str, tuple[tuple[str, str], ...]]] = {
    "replicate": (("default", "replicate_f"), ("floor-40", "replicate_f_floor_40")),
    "case_control": (
        ("bootstrap", "case_control_bootstrap"),
        ("sandwich", "case_control_sandwich"),
    ),
    "two_phase": (("augmented", "chi_square_two_phase"),),
}
BAND_REFERENCES: Final[Mapping[str, str]] = {
    "replicate": "replicate_t",
    "case_control": "normal_case_control",
    "two_phase": "normal_two_phase",
}


def _member_hits(payloads: list[dict[str, Any]], form: str, name: str, level: float) -> list[bool]:
    """Whether each key's member ``name`` is below ``level``; a tested member with no
    p-value counts as below it, an untested one is left out."""
    hits = []
    for p in payloads:
        member = p["forms"][form].get(name)
        if member is None or not member["tested"]:
            continue
        hits.append(member["p"] is None or member["p"] < level)
    return hits


def _any_below(members: Mapping[str, Any], family: int) -> bool:
    return any(
        m["tested"] and (m["p"] is None or m["p"] < ALPHA / family) for m in members.values()
    )


def summarize(records: pd.DataFrame) -> dict[str, Any]:
    """Every gate of the design pilot, read by code, and the decision each one makes.

    A gate's ``role`` is ``"stop"`` or ``"candidate"``. A candidate gate decides whether a
    form ships, and its failure selects the fallback. A stop gate checks the pilot itself;
    ``stop`` lists the stop gates that failed.
    """
    out: dict[str, Any] = {"gates": {}, "recorded": {}, "decisions": {}}
    gates, recorded, decisions = out["gates"], out["recorded"], out["decisions"]

    def gate(name: str, role: str, entry: dict[str, Any], passed: bool) -> bool:
        gates[name] = {**entry, "role": role, "pass": bool(passed)}
        return bool(passed)

    for kind, groups in PARTS.items():
        present = {g: _payloads(records, g) for g in groups}
        present = {g: v for g, v in present.items() if v}
        if not present:
            continue
        shipped = "numbers_only"
        for form, label in FORMS[kind]:
            verdicts = []
            for group, payloads in present.items():
                names = sorted({n for p in payloads for n in p["forms"][form]})
                tested = [
                    all(p["forms"][form].get(n, {}).get("tested", False) for n in names)
                    for p in payloads
                ]
                gate(
                    f"{group} {form} tested",
                    "stop",
                    {"share": float(np.mean(tested)), "floor": TESTED_SHARE},
                    bool(names) and float(np.mean(tested)) >= TESTED_SHARE,
                )
                for name in names:
                    rate = _rate(_member_hits(payloads, form, name, REFERENCE_LEVEL))
                    verdicts.append(
                        gate(
                            f"{group} {form} {name} reference",
                            "candidate",
                            {**rate, "level": REFERENCE_LEVEL},
                            _reference_gate(rate, REFERENCE_LEVEL),
                        )
                    )
                families = [p.get("family", 2) for p in payloads]
                rate = _rate(
                    [
                        _any_below(p["forms"][form], f)
                        for p, f in zip(payloads, families, strict=True)
                    ]
                )
                verdicts.append(
                    gate(
                        f"{group} {form} family-wise",
                        "candidate",
                        {**rate, "ceiling": FAMILY_CEILING},
                        _family_gate(rate),
                    )
                )
                recorded[f"{group} {form} omissions"] = sorted(
                    {
                        str(m["omission"])
                        for p in payloads
                        for m in p["forms"][form].values()
                        if m["omission"] is not None
                    }
                )
                recorded[f"{group} {form} groups"] = _spread(
                    [m["groups"] for p in payloads for m in p["forms"][form].values()]
                )
                recorded[f"{group} {form} references"] = sorted(
                    {str(m["reference"]) for p in payloads for m in p["forms"][form].values()}
                )
            if verdicts and all(verdicts):
                shipped = label
                break
        decisions[f"{kind} member"] = shipped

        band_verdicts = []
        for group, payloads in present.items():
            hits = []
            for p in payloads:
                ps = p["bands"]["p"]
                family = p["bands"]["family"]
                hits.append(any(v is None or v < ALPHA / family for v in ps))
            rate = _rate(hits)
            band_verdicts.append(
                gate(
                    f"{group} bands family-wise",
                    "candidate",
                    {**rate, "ceiling": FAMILY_CEILING},
                    _family_gate(rate),
                )
            )
            recorded[f"{group} band references"] = sorted(
                {str(p["bands"]["reference"]) for p in payloads}
            )
            recorded[f"{group} seconds"] = _spread(
                records.loc[records["group"] == group, "seconds"].tolist()
            )
        decisions[f"{kind} bands ({BAND_REFERENCES[kind]})"] = (
            "tested" if all(band_verdicts) else "descriptive"
        )

        if kind == "replicate":
            for group, payloads in present.items():
                seen = sorted(
                    {
                        m["design_df"]
                        for p in payloads
                        for form in p["forms"].values()
                        for m in form.values()
                        if m["tested"]
                    }
                    | {p["bands"]["df"] for p in payloads}
                )
                expected = payloads[0]["nu"]
                gate(
                    f"{group} design degrees of freedom",
                    "stop",
                    {"seen": seen, "expected": expected},
                    seen == [expected],
                )
    out["stop"] = [
        name for name, entry in gates.items() if entry["role"] == "stop" and not entry["pass"]
    ]
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="inverse_weight_calibration_designs_pilot")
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
        records = pd.read_parquet(arguments.output / "p0c-designs-records.parquet")
        summary = clean(summarize(records))
        text = json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n"
        (arguments.output / "p0c-designs-summary.json").write_text(text, encoding="utf-8")
        sys.stdout.write(
            json.dumps({"decisions": summary["decisions"], "stop": summary["stop"]}) + "\n"
        )


if __name__ == "__main__":
    main()


__all__ = ["GROUPS", "PARTS", "chunks", "merge", "run", "shard_chunks", "summarize"]
