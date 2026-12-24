"""X314 independent D/W extension only. Require the frozen pilot in --prior."""

from __future__ import annotations

import argparse
from pathlib import Path

from tests.studies import drtmle_sparse_support as core

# Also exposed for the runner's independent checkpoint reference.
_environment = core._environment
_validate = core._validate
PHASES = {"smoke": "ext_smoke", "pilot": "extension"}
PRIOR = {
    "plans": "11b74042d4ff8ff071ec7dd1577ca52632db090d",
    "manifest_sha256": "32f2c0226931274177ae4f06a7a0c1eaefedf61c5d4f7346a4d557ef9ec535f3",
    "summary_sha256": "32fff2d4aba87f66c323017a4bdc042266d8b59d1877615a015fcc08be5bba1f",
}


def schedule() -> tuple[dict[str, list[core.Job]], dict[str, dict[str, int]]]:
    jobs, boot = core.full_schedule()
    return (
        {key: jobs[name] for key, name in PHASES.items()},
        {key: boot[name] for key, name in PHASES.items()},
    )


def manifest(phase: str, jobs: list[core.Job], boot: dict[str, int], env: dict) -> dict:
    return {
        "phase": phase,
        "environment": env,
        "seed": core.PRIMARY.seed,
        "bootstrap": boot,
        "schedule_sha256": core._digest([job.metadata() for job in jobs]),
        "draws_per_cell": core.EXTENSION[PHASES[phase]],
        "cells": list(core.EXTENSION_CELLS),
        "prior": PRIOR,
    }


def _records(directory: Path, jobs: list[core.Job], run: str) -> tuple[dict[str, list[dict]], str]:
    rows: dict[str, list[dict]] = {}
    checksums = {}

    def collect(job: core.Job, entry: dict) -> None:
        rows.setdefault(job.cell, []).append(entry["row"])
        checksums[job.filename] = entry["sha256"]

    if core._restore(directory, jobs, run, collect=collect):
        raise ValueError("missing checkpoints")
    return rows, core._digest(checksums)


def _prior(directory: Path, jobs: list[core.Job]) -> tuple[dict[str, list[dict]], dict]:
    if directory.is_symlink() or any(p.suffix == ".tmp" for p in directory.iterdir()):
        raise ValueError("expected an immutable prior directory")
    spec = core._read(directory / "manifest.json")
    summary = core._read(directory / "summary.json")
    run = core._digest(spec)
    if (
        run != PRIOR["manifest_sha256"]
        or core._digest(summary) != PRIOR["summary_sha256"]
        or summary["run"] != run
        or spec["schedule_sha256"] != core._digest([job.metadata() for job in jobs])
    ):
        raise ValueError("wrong frozen pilot or schedule")
    rows, digest = _records(directory, jobs, run)
    if digest != summary["draws_sha256"]:
        raise ValueError("frozen pilot draw set mismatch")
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    prior = args.prior.resolve()
    if (
        root.is_relative_to(core.ROOT)
        or root.is_relative_to(prior)
        or prior.is_relative_to(root)
        or args.output.is_symlink()
    ):
        parser.error("use a dedicated output directory outside the checkout and frozen pilot")
    env = _environment(args.workers)
    root.mkdir(parents=True, exist_ok=True)
    allowed = {"smoke"} if args.phase == "pilot" else set()
    if args.resume:
        allowed.add(args.phase)
    if any(p.name not in allowed for p in root.iterdir()):
        parser.error("unexpected output contents (use --resume for a partial phase)")
    if (root / args.phase / "summary.json").exists():
        parser.error("phase already complete")
    jobs, seeds = core.full_schedule()
    prior_rows, prior_summary = _prior(args.prior, jobs["pilot"])

    def aggregate(directory: Path, queue: list[core.Job], boot: dict[str, int], run: str) -> dict:
        rows, digest = _records(directory, queue, run)
        result = {"run": run, "draws_sha256": digest}
        if queue[0].phase == "ext_smoke":
            from tests.studies.drtmle_sparse_support_metrics import summarize

            result["summaries"] = {
                cell: summarize(cell, rows[cell], phase="ext_smoke", bootstrap_seed=boot[cell])
                for cell in core.EXTENSION_CELLS
            }
        else:
            from tests.studies.drtmle_sparse_support_confirmation import extension_report

            result.update(extension_report(prior_rows, prior_summary, rows, boot))
        return result

    for phase, key in PHASES.items():
        verify = phase != args.phase
        core._run_phase(
            root / phase,
            manifest(phase, jobs[key], seeds[key], env),
            jobs[key],
            aggregate,
            resume=args.resume or verify,
            verify_only=verify,
        )
        if not verify:
            break


if __name__ == "__main__":
    main()
