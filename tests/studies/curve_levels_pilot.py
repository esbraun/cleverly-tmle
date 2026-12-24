"""X316 Wave A, fixed owner fits only. Collect paired vectors for design review.

Run one slug at a time under the shared clean-tree and thread guards. Smoke uses
two separate draws. A reviewed extension collects only the new pilot suffix.
Each invocation needs its own scratch directory outside the checkout. Resume
with the same arguments and --resume. Combine complete shards with --merge
DIR ... instead of fitting. None of these paths declares or certifies a study.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from cleverly.validation._failures import failure_call, recordable
from tests.canonical.declared_run import outside, thread_refusals
from tests.diagnostics.rm18_shared import refusals, run_log
from tests.studies import curve_levels as curves
from tests.studies.evidence import replication
from tests.studies.evidence.manifest import provenance

DESIGNS = {d.slug: d for d in curves.WAVE_A}
SPANS = {"smoke": range(2), "pilot": range(400), "extension": range(400, 1600)}
Row = dict[str, Any]


def seed(design: curves.Design, phase: str, replicate: int) -> int:
    if replicate not in SPANS[phase]:
        raise ValueError("replicate outside the requested span")
    if phase != "smoke":
        return curves.sample_seed(design, "pilot", replicate)
    sequence = np.random.SeedSequence(design.seed + 9, spawn_key=(0, replicate))
    return int.from_bytes(sequence.generate_state(4).astype("<u4").tobytes(), "little")


def keys(phase: str, shard: tuple[int, int]) -> list[int]:
    if shard[1] > len(SPANS[phase]):
        raise ValueError("empty shard")
    return [i for i in SPANS[phase] if replication.in_shard(i, shard)]


def _identity(design: curves.Design, phase: str, i: int) -> Row:
    return {
        "phase": phase,
        "slug": design.slug,
        "replicate": i,
        "sample_seed": str(seed(design, phase, i)),
        "n": design.n,
        "n_folds": design.n_folds,
        "random_state": 0,
    }


def _diagnostics(result: Any) -> Row:
    """Read the score rows at each node, including unscored plans of G17."""
    fits = []
    for fit in result.fits.values():
        nodes = []
        for node in fit.scored_nodes:
            mask = node.trained_on
            raw = fit.cumulative_unbounded[mask, node.time - 1]
            bounded = fit.cumulative[mask, node.time - 1]
            nodes.append(
                {
                    "time": int(node.time),
                    "scored": int(mask.sum()),
                    "min_raw": float(raw.min()) if raw.size else None,
                    "clipped": int(np.count_nonzero(raw != bounded)),
                }
            )
        fits.append(
            {
                "plan": fit.regimen.label,
                "visit": int(fit.horizon),
                "converged": bool(fit.converged),
                "iterations": (
                    [int(fit.hazard.n_iter)]
                    if fit.hazard is not None
                    else [int(s.fluctuation.n_iter) for s in fit.steps if s.fluctuation]
                ),
                "max_weight": float(fit.max_weight),
                "effective_n": float(fit.effective_n),
                "nodes": nodes,
            }
        )
    return {
        "data_fingerprint": result.provenance.data_fingerprint,
        "fold_fingerprint": result.provenance.fold_fingerprint,
        "status": result.inference_status,
        "fits": fits,
    }


def _peak_kib() -> int:
    # The run-only workers are Linux VMs. This is a process high-water mark.
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def collect(
    design: curves.Design,
    phase: str,
    i: int,
    *,
    sample: Callable,
    fit: Callable,
    extract: Callable,
    diagnostics: Callable,
    peak_kib: Callable[[], int],
) -> Row:
    """One draw. Never redraw a failed fit or substitute a plug-in interval."""
    row = _identity(design, phase, i)
    row.update(error=None, levels=[], fit_warnings=[], diagnostics=None)
    wall, cpu = time.perf_counter(), time.process_time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame = sample(design, design.n, int(row["sample_seed"]))
        start_fit = time.perf_counter()
        try:
            result = fit(design, frame)
        except Exception as exc:
            if not recordable(exc):
                raise
            row["error"] = {
                "stage": "fit",
                "call": failure_call(exc),
                "type": type(exc).__name__,
                "message": str(exc),
            }
        else:
            row["fit_warnings"] = [[w.category, w.message, w.count] for w in result.fit_warnings]
            row["diagnostics"] = diagnostics(result)
            try:
                observations = extract(design, result)
            except curves.InvalidInterval as exc:
                row["error"] = {
                    "stage": "extract",
                    "call": "extract",
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            else:
                row["levels"] = [
                    {
                        "name": obs.level.name,
                        "estimate": float(obs.estimate),
                        "std_error": float(obs.std_error),
                        "lower": float(obs.lower),
                        "upper": float(obs.upper),
                        "covered": bool(obs.lower <= obs.level.truth <= obs.upper),
                    }
                    for obs in observations
                ]
        finally:
            row["fit_and_read_seconds"] = time.perf_counter() - start_fit
    row["warnings"] = [[w.category.__name__, str(w.message)] for w in caught]
    row["cpu_seconds"] = time.process_time() - cpu
    row["wall_seconds"] = time.perf_counter() - wall
    row["worker_peak_kib"] = peak_kib()
    return row


def _invalid(row: Row) -> str | None:
    # The shared driver's validate channel keeps the entire failure in its
    # checkpoint message. JSON escapes embedded newlines before normalization.
    return None if row["error"] is None else json.dumps({"pilot_loss": row}, allow_nan=False)


def _vectors(outcomes: replication.Outcomes) -> list[Row]:
    rows = list(outcomes.fitted)
    for pos, failure in zip(outcomes.failed, outcomes.failures.to_dict("records"), strict=True):
        # A recordable exception outside the handled fit/extraction paths
        # (e.g. in sampling) has no pilot vector. Keep its original context.
        if (
            failure["class"] != replication.INVALID_RESULT
            or failure["stage"] != replication.ROW_STAGE
        ):
            raise RuntimeError(f"unexpected pilot failure at {outcomes.keys[pos]}: {failure}")
        try:
            row = json.loads(failure["message"])["pilot_loss"]
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError(f"invalid pilot failure at {outcomes.keys[pos]}: {failure}") from exc
        if (
            not isinstance(row, dict)
            or row.get("replicate") != outcomes.keys[pos]
            or not row.get("error")
        ):
            raise RuntimeError(f"invalid pilot failure at {outcomes.keys[pos]}: {failure}")
        del failure["message"]
        row["failure_record"] = failure
        rows[pos] = row
    return rows


def _fit(
    design: curves.Design, phase: str, indices: list[int], output: Path, jobs: int
) -> list[Row]:
    def worker(i: int, _: None) -> Row:
        return collect(
            design,
            phase,
            i,
            sample=curves.draw_from_seed,
            fit=curves.fit,
            extract=curves.extract,
            diagnostics=_diagnostics,
            peak_kib=_peak_kib,
        )

    outcomes = replication.fit_replicates(
        indices,
        worker,
        n_jobs=jobs,
        label=f"curve-levels-{phase}",
        implementation="cleverly",
        cell_of=lambda i: design.slug,
        replicate_of=int,
        seed_of=lambda i: seed(design, phase, i),
        checkpoint=output / "checkpoints",
        validate=_invalid,
    )
    return _vectors(outcomes)


def _check_diagnostics(design: curves.Design, diagnostics: Row | None) -> None:
    if (
        not diagnostics
        or not diagnostics.get("fold_fingerprint")
        or not diagnostics.get("data_fingerprint")
        or diagnostics.get("status") != "influence_curve"
    ):
        raise ValueError("invalid fit diagnostics")
    # G17 scores only arm1, but the owner fitted every static arm.
    plans = {
        "survival": ("arm0", "arm1"),
        "three_arm": ("arm0", "arm1", "arm2"),
        "three_arm_s3": ("arm0", "rule", "policy"),
    }[design.law]
    expected = {(plan, level.visit) for plan in plans for level in design.levels}
    fits = diagnostics.get("fits", [])
    if len(fits) != len(expected) or {(f["plan"], f["visit"]) for f in fits} != expected:
        raise ValueError("incomplete fitted plan diagnostics")
    for fit in fits:
        visit = fit["visit"]
        if (
            type(visit) is not int
            or type(fit["converged"]) is not bool
            or len(fit["iterations"]) != (1 if design.owner == "hazard" else visit)
            or any(type(k) is not int or k < 0 for k in fit["iterations"])
            or not isfinite(fit["max_weight"])
            or fit["max_weight"] < 0
            or not isfinite(fit["effective_n"])
            or fit["effective_n"] < 0
            or len(fit["nodes"]) != visit
        ):
            raise ValueError("invalid targeting or support diagnostics")
        for time_index, node in enumerate(fit["nodes"], 1):
            scored, clipped, raw = node["scored"], node["clipped"], node["min_raw"]
            if (
                type(node["time"]) is not int
                or node["time"] != time_index
                or type(scored) is not int
                or type(clipped) is not int
                or not 0 <= clipped <= scored <= design.n
                or (scored == 0 and raw is not None)
                or (scored > 0 and (raw is None or not isfinite(raw) or not 0 <= raw <= 1))
            ):
                raise ValueError("invalid scored node diagnostics")


def check(design: curves.Design, phase: str, indices: list[int], rows: list[Row]) -> None:
    """Verify a complete ordered join, including each unsuccessful vector."""
    if [row["replicate"] for row in rows] != indices:
        raise ValueError("missing, duplicated or unordered draws")
    for i, row in zip(indices, rows, strict=True):
        if any(row[k] != v for k, v in _identity(design, phase, i).items()):
            raise ValueError("wrong draw identity")
        if (
            not all(
                isfinite(row[k]) and row[k] >= 0
                for k in ("cpu_seconds", "wall_seconds", "fit_and_read_seconds", "worker_peak_kib")
            )
            or row["fit_and_read_seconds"] > row["wall_seconds"]
        ):
            raise ValueError("invalid pilot clocks")
        if not isinstance(row["warnings"], list) or not isinstance(row["fit_warnings"], list):
            raise ValueError("missing warnings")
        error = row["error"]
        if error is not None:
            failure = row["failure_record"]
            if (
                row["levels"]
                or not error["type"]
                or error["stage"] not in ("fit", "extract")
                or (error["stage"] == "extract" and error["type"] != "InvalidInterval")
                or failure["class"] != replication.INVALID_RESULT
                or failure["stage"] != replication.ROW_STAGE
                or failure["seed"] != row["sample_seed"]
                or failure["replicates"] != str(i)
                or failure["scenarios"] != design.slug
            ):
                raise ValueError("invalid failed draw")
            if error["stage"] == "fit":
                if row["diagnostics"] is not None or row["fit_warnings"]:
                    raise ValueError("unexpected completed fit diagnostics")
                continue
        elif "failure_record" in row:
            raise ValueError("unexpected failure record")
        _check_diagnostics(design, row["diagnostics"])
        if error is not None:
            continue
        for level, value in zip(design.levels, row["levels"], strict=True):
            low, high = value["lower"], value["upper"]
            if (
                level.name != value["name"]
                or not all(map(isfinite, (value["estimate"], value["std_error"], low, high)))
                or value["std_error"] <= 0
                or low >= high
                or value["covered"] is not bool(low <= level.truth <= high)
            ):
                raise ValueError("invalid released level")


def prepare(output: Path, spec: Row, *, resume: bool) -> None:
    """Bind checkpoints to one pushed revision, stack, design, span and shard."""
    path = output / "request.json"
    text = json.dumps(spec, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if resume:
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            raise ValueError("resume request differs from checkpointed run")
        return
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("nonempty output without --resume")
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def merge(design: curves.Design, phase: str, spec: Row, directories: Sequence[Path]) -> list[Row]:
    """Read shards in index order. The final check excludes gaps across shards."""
    rows = []
    for index, directory in enumerate(directories, 1):
        shard = (index, len(directories))
        expected = {**spec, "shard": list(shard)}
        actual = json.loads((directory / "request.json").read_text(encoding="utf-8"))
        if actual != json.loads(json.dumps(expected)):
            raise ValueError("wrong shard request")
        with gzip.open(directory / "vectors.json.gz", "rt", encoding="utf-8") as handle:
            part = json.load(handle)
        check(design, phase, keys(phase, shard), part)
        rows.extend(part)
    rows.sort(key=lambda row: row["replicate"])
    check(design, phase, list(SPANS[phase]), rows)
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", choices=DESIGNS, required=True)
    parser.add_argument("--phase", choices=SPANS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "TOTAL"))
    mode.add_argument("--merge", type=Path, nargs="+", help="shard directories in index order")
    args = parser.parse_args(argv)
    if not 2 <= args.jobs <= 6:
        parser.error("checkpoint workers require at least two jobs, with at most six per VM")
    output = outside(args.output, "curve levels")
    refused = refusals(False) + thread_refusals()
    if refused:
        raise SystemExit("refused:\n  " + "\n  ".join(refused))
    design, phase = DESIGNS[args.design], args.phase
    shard = tuple(args.shard or (1, 1))
    indices = keys(phase, shard)
    spec = {
        "provenance": provenance(),
        "design": asdict(design),
        "phase": phase,
        "shard": None if args.merge else list(shard),
        "jobs": args.jobs,
    }
    prepare(output, spec, resume=args.resume)
    with run_log(output, f"X316 {design.slug} {phase}", argv=argv):
        if args.merge:
            rows = merge(design, phase, spec, args.merge)
        else:
            rows = _fit(design, phase, indices, output, args.jobs)
        check(design, phase, indices, rows)
        temp = output / "vectors.tmp"
        with gzip.open(temp, "wt", encoding="utf-8") as handle:
            json.dump(rows, handle, allow_nan=False)
        temp.replace(output / "vectors.json.gz")
        failed = sum(row["error"] is not None for row in rows)
        print(f"{len(rows)} draws, {failed} failed, {len(rows) - failed} complete")
        if phase == "smoke" and failed:
            raise RuntimeError("failed smoke draw")


if __name__ == "__main__":
    main()
