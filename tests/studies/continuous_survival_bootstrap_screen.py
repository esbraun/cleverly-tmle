"""Screen bootstrap fits for refits whose initial survival underflows (the bounded-change step).

Exploratory, not a study.  Before the engine computed deep pairs, a bootstrap refit whose initial
survival fell below ``SURVIVAL_UNDERFLOW`` at the grid's end, for any unit and arm, was refused;
too many such refits withheld the fit's bootstrap.  The committed records of
``continuous-survival-bootstrap`` and ``continuous-survival-bootstrap-cross-fitted`` do not carry
the refits a fit lost, so the fits whose result the change can move are named by this screen
before any replacement fit.

For each fit the screen runs the study's own fit with its recorded seed.  The original sample's
fit runs in full; the bootstrap then draws each refit's row index and fold plan exactly as
``ContinuousSurvivalTMLE._bootstrap`` draws them (its design, ``_replicate_index`` and
``replicate_plan``), and runs only the refit's initial pass, where the refusal was raised.  A
refit is an *underflow refit* when that pass finds a deep pair
(``_Initial.underflow_share > 0``) or, on a tree before the change, raises the underflow
refusal.  Every other refusal is recorded with its reason.  Each refit's seed and the sha256 of
its row index are written, so two trees' screens can be compared refit by refit::

    python -m tests.studies.continuous_survival_bootstrap_screen run --write DIR --fit b1:2894
    python -m tests.studies.continuous_survival_bootstrap_screen validate --write DIR --jobs 4

``validate`` screens the four fits whose bootstrap the committed records withheld and requires
0, 34, 0 and 7 underflow refits for ``b1`` 27, ``b1`` 2894, ``b2`` 171 and ``b2`` 543, the
counts that full refits read from each failed refit's reason; it also requires the other
refusals (9, 0, 6, 0) to be the no-cause-2-event refusal.  A screen that misses any count is
not run over the studies.

**Sharded screen.**  ``shard`` screens every ``k``-th fit of the two studies (fit ``i - 1``,
``i - 1 + k``, ... of the list of ``b1`` fits then ``b2`` fits), writing each fit's JSON under
``DIR/fits/`` as it finishes, so a stopped shard resumes where it stopped.  ``DIR/shard.json``
holds the shard's resume key (the shard, its key count, the commit and the library versions)
and ``complete``; a shard refuses a directory written under another key, a dirty tree, or a
thread variable other than 1.  ``merge`` checks that the shards are complete, ran one commit
under one set of versions, and cover every fit exactly once, then writes the flagged refits::

    python -m tests.studies.continuous_survival_bootstrap_screen shard --shard 3/10 --write DIR --jobs 4
    python -m tests.studies.continuous_survival_bootstrap_screen merge DIR1 ... DIR10 --output OUT
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import time
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

#: ``fit -> (underflow refits, other refusals)`` that full refits of the withheld fits read.
EXPECTED: dict[str, tuple[int, int]] = {
    "b1:27": (0, 9),
    "b1:2894": (34, 0),
    "b2:171": (0, 6),
    "b2:543": (7, 0),
}

#: The start of the refusal the screen counts on a tree before the change.
OLD_REFUSAL = "The initial survival falls below"
#: The start of the other refusal the withheld fits lost refits to.
NO_EVENT = "has no event of cause"


class _Stop(Exception):
    """Raised at the end of a refit's initial pass, carrying its deep-pair share."""

    def __init__(self, share: float | None) -> None:
        super().__init__()
        self.share = share


def _study(which: str) -> tuple[Any, str, bool]:
    if which == "b1":
        from tests.studies import continuous_survival_bootstrap as module

        return module, "b1_in_sample", False
    from tests.studies import continuous_survival_bootstrap_cross_fitted as module

    return module, "b2_cross_fitted", True


@contextlib.contextmanager
def _screened(found: list[dict[str, Any]]) -> Iterator[None]:
    """Replace the bootstrap's refits by their initial passes, serially, recording each."""
    from cleverly.survival import engine

    def initial_only(estimator: Any, data: Any, sequence: Any, seed: int) -> tuple:
        index = engine._replicate_index(data, sequence)
        row: dict[str, Any] = {
            "refit": len(found),
            "seed": int(seed),
            "index_sha256": hashlib.sha256(np.ascontiguousarray(index).tobytes()).hexdigest(),
            "deep_share": np.nan,
            "underflow": False,
            "reason": "",
        }
        target = engine.ContinuousSurvivalTMLE._target

        def stop(self: Any, initial: Any, *args: Any, **kwargs: Any) -> Any:
            raise _Stop(getattr(initial, "underflow_share", None))

        engine.ContinuousSurvivalTMLE._target = stop  # type: ignore[method-assign]
        try:
            sample = engine.resample(data, index)
            plan = engine.replicate_plan(
                index,
                sample.event,
                cross_fit=estimator.cross_fit,
                n_folds=estimator.n_folds,
                learner_folds=estimator.learner_folds,
                seed=seed,
            )
            estimator._copy(seed)._fit_data(sample, plan=plan)
        except _Stop as stopped:
            if stopped.share is not None:
                row["deep_share"] = float(stopped.share)
                row["underflow"] = stopped.share > 0
        except Exception as error:  # every refusal is recorded by its reason
            message = str(error).split(". ")[0].strip()
            row["reason"] = f"{type(error).__name__}: {message}"
            row["underflow"] = message.startswith(OLD_REFUSAL)
        finally:
            engine.ContinuousSurvivalTMLE._target = target  # type: ignore[method-assign]
        found.append(row)
        return None, "screened", False

    saved = (engine._drawn_replicate, engine.map_parallel, engine.attach_bootstrap)
    engine._drawn_replicate = initial_only  # type: ignore[assignment]
    engine.map_parallel = lambda work, payloads, n_jobs=1: [work(*p) for p in payloads]  # type: ignore[assignment]
    engine.attach_bootstrap = lambda result, *args, **kwargs: result  # type: ignore[assignment]
    try:
        yield
    finally:
        engine._drawn_replicate, engine.map_parallel, engine.attach_bootstrap = saved


def screen(fit: str) -> dict[str, Any]:
    """One fit's screen: its refits, the underflow refits and every other refusal."""
    from tests.studies import continuous_survival_bootstrap as gated
    from tests.studies.evidence.seeds import replicate_seed

    which, replicate = fit.split(":")
    module, scenario, cross = _study(which)
    frame, _ = module.draw_scenario(scenario, gated.PRIMARY_N, int(replicate))
    seed = replicate_seed(module.STUDY, scenario, int(replicate))
    found: list[dict[str, Any]] = []
    started = time.perf_counter()
    with _screened(found), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gated.registered.fit_with(
            frame, gated.engine(cross_fit=cross, n_bootstrap=gated.N_BOOTSTRAP, seed=seed)
        )
    reasons = collections.Counter(row["reason"] for row in found if row["reason"])
    return {
        "fit": fit,
        "seed": int(seed),
        "refits": len(found),
        "underflow_refits": sum(bool(row["underflow"]) for row in found),
        "other_refusals": sum(bool(row["reason"]) and not row["underflow"] for row in found),
        "reasons": dict(reasons),
        "seconds": round(time.perf_counter() - started, 1),
        "rows": found,
    }


def run(write: Path, fits: Sequence[str], n_jobs: int) -> list[dict[str, Any]]:
    """Screen ``fits`` and write one JSON file per fit under ``write``."""
    from cleverly.utils.parallel import map_parallel

    write.mkdir(parents=True, exist_ok=True)
    out = map_parallel(screen, list(fits), n_jobs=n_jobs)
    for result in out:
        name = result["fit"].replace(":", "_")
        (write / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
    return out


def validate(write: Path, n_jobs: int) -> bool:
    """Screen the four withheld fits and check each count; print one line per fit."""
    passed = True
    for result in run(write, list(EXPECTED), n_jobs):
        underflow, other = EXPECTED[result["fit"]]
        reasons_ok = all(NO_EVENT in reason for reason in result["reasons"] if reason) or (
            result["other_refusals"] == 0
        )
        ok = (
            result["refits"] == 500
            and result["underflow_refits"] == underflow
            and result["other_refusals"] == other
            and reasons_ok
        )
        passed &= ok
        print(
            f"{result['fit']}: {result['underflow_refits']} underflow, "
            f"{result['other_refusals']} other of {result['refits']} "
            f"({'ok' if ok else 'MISS'}, {result['seconds']} s)",
            flush=True,
        )
    return passed


def compare(side_a: Path, side_b: Path) -> list[str]:
    """Refit by refit, where two trees' screens differ in seed, index or underflow."""
    out = []
    for path in sorted(side_a.glob("*.json")):
        a = json.loads(path.read_text())["rows"]
        b = json.loads((side_b / path.name).read_text())["rows"]
        for x, y in zip(a, b, strict=True):
            for field in ("seed", "index_sha256", "underflow"):
                if x[field] != y[field]:
                    out.append(f"{path.stem} refit {x['refit']}: {field} {x[field]} != {y[field]}")
    return out


#: The thread variables a shard requires to be 1.
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
#: The distributions whose versions are part of a shard's resume key.
VERSIONED = ("numpy", "scipy", "pandas", "scikit-learn", "joblib")
#: More failed refits than this withhold a fit's bootstrap (1% of 500).
WITHHELD_ABOVE = 5


def all_fits() -> list[str]:
    """Every fit of the two studies: the ``b1`` fits, then the ``b2`` fits."""
    from tests.studies import continuous_survival_bootstrap as gated
    from tests.studies import continuous_survival_bootstrap_cross_fitted as cross_fitted

    return [f"b1:{r}" for r in range(gated.STUDY.replicates)] + [
        f"b2:{r}" for r in range(cross_fitted.STUDY.replicates)
    ]


def shard_fits(index: int, count: int) -> list[str]:
    """Shard ``index`` of ``count``, counted from 1: every ``count``-th fit."""
    if not 1 <= index <= count:
        raise ValueError(f"shard {index}/{count} is out of range")
    return all_fits()[index - 1 :: count]


def _resume_key(index: int, count: int, keys: int) -> dict[str, Any]:
    import importlib.metadata
    import platform
    import subprocess

    root = Path(__file__).resolve().parents[2]
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                            check=True, cwd=root).stdout  # fmt: skip
    if status.strip():
        raise SystemExit("refused: the tree is not clean")
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True, cwd=root).stdout.strip()  # fmt: skip
    versions = {"python": platform.python_version()} | {
        name: importlib.metadata.version(name) for name in VERSIONED
    }
    return {"shard": f"{index}/{count}", "keys": keys, "head": head, "versions": versions}


def _fit_path(write: Path, fit: str) -> Path:
    return write / "fits" / (fit.replace(":", "_") + ".json")


def run_shard(write: Path, index: int, count: int, n_jobs: int) -> dict[str, Any]:
    """Screen one shard, one JSON per fit as it finishes; resume from the files present."""
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    wrong = [name for name in THREAD_VARIABLES if os.environ.get(name) != "1"]
    if wrong:
        raise SystemExit(f"refused: set {', '.join(wrong)} to 1")
    fits = shard_fits(index, count)
    key = _resume_key(index, count, len(fits))
    state_path = write / "shard.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if {name: state.get(name) for name in key} != key:
            raise SystemExit(f"refused: {write} was written under another resume key")
    else:
        if write.exists() and any(write.iterdir()):
            raise SystemExit(f"refused: {write} holds files and no shard.json")
        state = {**key, "complete": False, "seconds": 0.0}
    (write / "fits").mkdir(parents=True, exist_ok=True)
    state["complete"] = False
    state_path.write_text(json.dumps(state, indent=1) + "\n")
    todo = [fit for fit in fits if not _fit_path(write, fit).exists()]
    print(f"shard {index}/{count}: {len(fits)} fits, {len(todo)} to screen into {write}",
          flush=True)  # fmt: skip
    started = time.perf_counter()
    done = len(fits) - len(todo)
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futures = {pool.submit(screen, fit): fit for fit in todo}
        for future in as_completed(futures):
            result = future.result()
            path = _fit_path(write, result["fit"])
            partial = path.with_suffix(".part")
            partial.write_text(json.dumps(result, indent=1) + "\n")
            partial.replace(path)
            done += 1
            print(
                f"done {done} of {len(fits)}: {result['fit']} {result['underflow_refits']} "
                f"underflow, {result['other_refusals']} other, {result['seconds']} s",
                flush=True,
            )
    state["seconds"] = round(state["seconds"] + time.perf_counter() - started, 1)
    state["complete"] = all(_fit_path(write, fit).exists() for fit in fits)
    state_path.write_text(json.dumps(state, indent=1) + "\n")
    print(f"shard {index}/{count} wrote {done} fits; complete: {state['complete']}", flush=True)
    return state


def merge(directories: Sequence[Path], output: Path) -> dict[str, Any]:
    """One list of flagged refits from complete shards of one commit and one set of versions.

    Writes ``flagged-refits.csv`` (every underflow refit: study, fit, refit, seed, row-index
    hash, reason), ``fits.csv`` (per fit: refits, underflow refits, other refusals, whether
    the failed refits withheld its bootstrap) and ``merge.json``.
    """
    import pandas as pd

    from tests.studies import continuous_survival_bootstrap as gated
    from tests.studies import continuous_survival_bootstrap_cross_fitted as cross_fitted

    slugs = {"b1": gated.STUDY.slug, "b2": cross_fitted.STUDY.slug}
    states = [json.loads((d / "shard.json").read_text()) for d in directories]
    problems = [f"{s['shard']} is not complete" for s in states if not s["complete"]]
    if len({s["head"] for s in states}) != 1:
        problems.append(f"the shards ran different commits: {sorted({s['head'] for s in states})}")
    if len({json.dumps(s["versions"], sort_keys=True) for s in states}) != 1:
        problems.append(f"the shards ran different versions: {[s['versions'] for s in states]}")
    counts = {s["shard"].split("/")[1] for s in states}
    if len(counts) != 1 or sorted(int(s["shard"].split("/")[0]) for s in states) != list(
        range(1, int(next(iter(counts))) + 1)
    ):
        problems.append(f"the shards are not one complete set: {[s['shard'] for s in states]}")
    flagged, fits, seen = [], [], collections.Counter()
    for directory in directories:
        for path in sorted((directory / "fits").glob("*.json")):
            result = json.loads(path.read_text())
            seen[result["fit"]] += 1
            which, replicate = result["fit"].split(":")
            failed = result["underflow_refits"] + result["other_refusals"]
            fits.append({
                "study": slugs[which], "fit": int(replicate), "seed": result["seed"],
                "refits": result["refits"], "underflow_refits": result["underflow_refits"],
                "other_refusals": result["other_refusals"],
                "withheld": failed > WITHHELD_ABOVE, "seconds": result["seconds"],
            })  # fmt: skip
            flagged += [
                {
                    "study": slugs[which],
                    "fit": int(replicate),
                    "refit": row["refit"],
                    "seed": row["seed"],
                    "index_sha256": row["index_sha256"],
                    "reason": row["reason"],
                }
                for row in result["rows"]
                if row["underflow"]
            ]
    expected = set(all_fits())
    if set(seen) != expected or any(n != 1 for n in seen.values()):
        missing = sorted(expected - set(seen))[:5]
        twice = sorted(fit for fit, n in seen.items() if n != 1)[:5]
        problems.append(f"fits missing {missing} or screened twice {twice}")
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    output.mkdir(parents=True, exist_ok=False)
    fits_frame = pd.DataFrame(fits).sort_values(["study", "fit"], ignore_index=True)
    flagged_frame = pd.DataFrame(
        flagged, columns=["study", "fit", "refit", "seed", "index_sha256", "reason"]
    ).sort_values(["study", "fit", "refit"], ignore_index=True)
    fits_frame.to_csv(output / "fits.csv", index=False, lineterminator="\n")
    flagged_frame.to_csv(output / "flagged-refits.csv", index=False, lineterminator="\n")
    moved = fits_frame.loc[fits_frame["underflow_refits"] > 0]
    summary = {
        "head": states[0]["head"],
        "versions": states[0]["versions"],
        "shards": len(states),
        "fits": len(fits_frame),
        "underflow_refits": len(flagged_frame),
        "fits_with_underflow_refits": {
            slug: int((moved["study"] == slug).sum()) for slug in slugs.values()
        },
        "withheld_fits": fits_frame.loc[fits_frame["withheld"], ["study", "fit"]].values.tolist(),
        "seconds": sum(s["seconds"] for s in states),
    }
    (output / "merge.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "versions"}), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """Screen fits or a shard, merge shards, validate the screen, or compare two trees' screens."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("--write", type=Path, required=True)
    one.add_argument("--fit", action="append", required=True, help="b1:<replicate> or b2:<…>")
    one.add_argument("--jobs", type=int, default=1)
    check = commands.add_parser("validate")
    check.add_argument("--write", type=Path, required=True)
    check.add_argument("--jobs", type=int, default=1)
    part = commands.add_parser("shard")
    part.add_argument("--shard", required=True, help="i/k, counted from 1")
    part.add_argument("--write", type=Path, required=True)
    part.add_argument("--jobs", type=int, default=1)
    joined = commands.add_parser("merge")
    joined.add_argument("shards", type=Path, nargs="+")
    joined.add_argument("--output", type=Path, required=True)
    both = commands.add_parser("compare")
    both.add_argument("side_a", type=Path)
    both.add_argument("side_b", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.write, args.fit, args.jobs)
    elif args.command == "shard":
        index, count = (int(part) for part in args.shard.split("/"))
        run_shard(args.write, index, count, args.jobs)
    elif args.command == "merge":
        merge(args.shards, args.output)
    elif args.command == "validate":
        raise SystemExit(0 if validate(args.write, args.jobs) else 1)
    else:
        differences = compare(args.side_a, args.side_b)
        print("\n".join(differences) or "identical seeds, indices and underflow refits")


if __name__ == "__main__":
    main()
