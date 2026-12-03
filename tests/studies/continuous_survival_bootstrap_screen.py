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


def main(argv: Sequence[str] | None = None) -> None:
    """Screen fits, validate the screen, or compare two trees' screens."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("--write", type=Path, required=True)
    one.add_argument("--fit", action="append", required=True, help="b1:<replicate> or b2:<…>")
    one.add_argument("--jobs", type=int, default=1)
    check = commands.add_parser("validate")
    check.add_argument("--write", type=Path, required=True)
    check.add_argument("--jobs", type=int, default=1)
    both = commands.add_parser("compare")
    both.add_argument("side_a", type=Path)
    both.add_argument("side_b", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.write, args.fit, args.jobs)
    elif args.command == "validate":
        raise SystemExit(0 if validate(args.write, args.jobs) else 1)
    else:
        differences = compare(args.side_a, args.side_b)
        print("\n".join(differences) or "identical seeds, indices and underflow refits")


if __name__ == "__main__":
    main()
