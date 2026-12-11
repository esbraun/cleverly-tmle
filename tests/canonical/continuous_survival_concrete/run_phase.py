"""Run the ``concrete`` comparator phase of ``continuous-time-survival`` (roadmap X6 part f).

The phase is declared in :mod:`tests.studies.continuous_survival_concrete`: three paired cells,
500 draws each at n = 1,000, against R ``concrete`` 1.0.5 pinned by its CRAN archive tarball.
It runs on a machine with Docker, never in CI, and it never blocks a merge.  The registered
record's artifacts are not touched.

Usage, from the repository root::

    python -m tests.canonical.continuous_survival_concrete.run_phase --output SCRATCH
    python -m tests.canonical.continuous_survival_concrete.run_phase --output SCRATCH --publish

``SCRATCH`` is a directory outside the repository; a rerun with the same directory resumes.
The directory's ``run.json`` holds the resume key: the draws' seeds, the declaration, the
replicate count, the carried manifest (below) and the repository state that the shared driver
keys on (:func:`tests.canonical.regenerate.git_state`: ``HEAD``, and the digest of a dirty
tree).  A scratch written by another commit or another tree is refused, so its checkpointed
cleverly fits can never stand in for the current code's.
The run writes the draws, fits the cleverly side (``--jobs`` processes, each fit
single-threaded), builds ``cleverly-concrete:1.0.5`` from ``tests/canonical/concrete`` and runs
``run_concrete.R`` in it (``--r-cores`` workers; the harness checkpoints each replicate under
``SCRATCH/r-checkpoints``), then writes the tables and ``manifest.json`` under
``SCRATCH/artifacts``.  ``--publish`` copies them into this directory, where
``tests/unit/test_continuous_survival_concrete.py`` replays them.  ``--replicates`` below the
declared count is a smoke run, which ``--publish`` refuses.

``--carry-reference SHA`` refits the cleverly side alone and carries the ``concrete`` side from
the committed run, for a change that moves only the cleverly fits (the Fix-21 rerun of
``tests/canonical/reruns-pending.md``)::

    python -m tests.canonical.continuous_survival_concrete.run_phase --output SCRATCH \
        --carry-reference 00847e64d03ce17f1d9bb9f3bd559380008ca51c1593dfc47416c94b63915233 --publish

The committed ``manifest.json`` must have the digest ``SHA``, every artifact it names must have
its recorded digest, and its declaration and reference-source digests, and its digests of the
modules that write the draws (``continuous_survival_law.py`` and
``continuous_survival_concrete.py``), must equal the current ones; otherwise the run refuses before it draws anything.  The run then takes the ``concrete``
rows of the committed ``replicates.parquet`` and the ``concrete`` records of the committed
``failures.csv``, and writes the committed ``generated_with.reference`` block into the new
manifest with ``carried_from`` set to ``SHA``.  It builds no image and runs no container, so ``--r-cores`` is refused with it.
Carrying is valid only while the R inputs are unchanged: the draws and the R seeds are fixed per
cell and replicate, so ``concrete`` would fit the same rows again.  ``--output`` is still a new,
empty directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from tests.canonical.regenerate import Reference, failures_path, git_state, image_content
from tests.parallel import available_cores
from tests.studies import continuous_survival_concrete as phase
from tests.studies.evidence.manifest import (
    NEWLINE,
    hashes,
    provenance,
    read_rows,
    reference_hashes,
    write_csv,
    write_rows,
)
from tests.studies.evidence.registry import ROOT

# Each cleverly fit runs single-threaded; the processes are the parallelism.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = Path(__file__).resolve().parent
CANONICAL = ROOT / "tests" / "canonical"

REFERENCE = Reference(
    image=phase.IMAGE,
    runner=phase.RUNNER,
    mount_runner=True,
    extra_files=("study_harness.R",),
    build_context=CANONICAL / "concrete",
    runner_root=CANONICAL,
)


#: The modules that write the draws ``concrete`` fits.  A carry refuses unless the carried
#: manifest's ``study_module_sha256`` holds their current digests, so an edit to the law can
#: never pair new cleverly fits with ``concrete`` rows from other draws.
DRAW_MODULES = (
    "tests/studies/continuous_survival_law.py",
    "tests/studies/continuous_survival_concrete.py",
)

#: The run configuration a scratch directory holds, written by its first run.
CONFIGURATION = "run.json"


def configuration(replicates: int, carried: str | None = None) -> dict[str, Any]:
    """The resume key: what a scratch directory's draws, seeds, declaration and code are.

    ``carried`` is the digest of the committed manifest whose ``concrete`` side the run carries,
    or ``None`` for a run of the reference.  ``code`` is the repository state the shared driver
    keys on, so a scratch from another commit, or another dirty tree, is refused.
    """

    def digest(values: Any) -> str:
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()

    return {
        "replicates": replicates,
        "sample_seeds_sha256": digest(
            [phase.sample_seed(cell, r) for r in range(replicates) for cell in phase.CELLS]
        ),
        "group_seeds_sha256": digest([phase.group_seed(r) for r in range(replicates)]),
        "declaration_sha256": digest(phase.declaration()),
        "carried_reference": carried,
        "code": git_state(),
    }


def claim(scratch: Path, replicates: int, carried: str | None = None) -> None:
    """Record the run in ``scratch``, or refuse a scratch written by another configuration."""
    path = scratch / CONFIGURATION
    wanted = configuration(replicates, carried)
    if path.exists():
        held = json.loads(path.read_text(encoding="utf-8"))
        if held != wanted:
            differing = sorted(key for key in wanted if held.get(key) != wanted[key])
            raise SystemExit(
                f"{scratch} holds a run with another configuration ({', '.join(differing)}); "
                "use a new --output directory"
            )
        return
    if any(scratch.iterdir()):
        raise SystemExit(f"{scratch} holds files but no {CONFIGURATION}; use an empty directory")
    path.write_text(json.dumps(wanted, indent=2, sort_keys=True) + NEWLINE, encoding="utf-8")


def coverage_gaps(rows: pd.DataFrame, failures: pd.DataFrame, replicates: int) -> list[str]:
    """Each (implementation, cell, replicate) the run declared that neither rows nor failures hold."""
    gaps = []
    fitted = set(zip(rows["implementation"], rows["scenario"], rows["replicate"], strict=True))
    failed: set[tuple[str, str, int]] = set()
    for record in failures.to_dict("records") if len(failures) else []:
        implementation = str(record["implementation"])
        if implementation == phase.REFERENCE:
            # A harness record names its group's scenarios and replicates, ';'-joined.
            for cell in str(record["scenarios"]).split(";"):
                for r in str(record["replicates"]).split(";"):
                    failed.add((phase.REFERENCE, cell, int(r)))
        else:
            for name, _ in phase.FITS[str(record["scenario"])]:
                failed.add((name, str(record["scenario"]), int(record["replicate"])))
    for cell in phase.CELLS:
        names = [name for name, _ in phase.FITS[cell]] + [phase.REFERENCE]
        for r in range(replicates):
            for name in names:
                if (name, cell, r) not in fitted and (name, cell, r) not in failed:
                    gaps.append(f"{name} {cell} {r}")
    return gaps


def write_inputs(scratch: Path, replicates: int) -> None:
    """The draws, the truths and the R seeds, written once per scratch directory."""
    samples = scratch / "samples.csv.gz"
    if not samples.exists():
        frames = [
            phase.sample_rows(cell, r, phase.draw(cell, r))
            for r in range(replicates)
            for cell in phase.CELLS
        ]
        # Replicate order, as the harness's stream reader requires; float repr round-trips.
        pd.concat(frames, ignore_index=True).to_csv(
            samples, index=False, compression="gzip", lineterminator=NEWLINE
        )
    write_csv(phase.truth_rows(phase.CELLS, replicates), scratch / "truth.csv")
    write_csv(phase.seed_rows(replicates), scratch / "seeds.csv")


def _fit_one(cell: str, replicate: int, directory: str) -> None:
    path = Path(directory) / f"{cell}-{replicate:04d}.csv"
    if path.exists():
        return
    try:
        rows = pd.DataFrame(phase.fit_replicate(cell, replicate), columns=list(phase.PHASE_COLUMNS))
    except Exception as error:  # a failed fit costs its replicate, and is recorded
        record = {"implementation": "cleverly", "scenario": cell, "replicate": replicate}
        record["message"] = f"{type(error).__name__}: {error}".replace("\n", " ")
        pd.DataFrame([record]).to_csv(path.with_suffix(".failure"), index=False)
        rows = pd.DataFrame(columns=list(phase.PHASE_COLUMNS))
    temporary = path.with_suffix(".tmp")
    write_csv(rows, temporary)
    temporary.replace(path)


def fit_python(scratch: Path, replicates: int, jobs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every cleverly fit, checkpointed per cell and replicate."""
    directory = scratch / "python"
    directory.mkdir(exist_ok=True)
    keys = [(cell, r) for r in range(replicates) for cell in phase.CELLS]
    joblib.Parallel(n_jobs=jobs, verbose=5)(
        joblib.delayed(_fit_one)(cell, r, str(directory)) for cell, r in keys
    )
    frames = [
        pd.read_csv(directory / f"{cell}-{r:04d}.csv", float_precision="round_trip")
        for cell, r in keys
    ]
    rows = pd.concat([frame for frame in frames if len(frame)], ignore_index=True)
    failed = sorted(directory.glob("*.failure"))
    failures = pd.concat([pd.read_csv(path) for path in failed]) if failed else pd.DataFrame()
    return rows.loc[:, list(phase.PHASE_COLUMNS)], failures


def run_reference(scratch: Path, cores: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``concrete`` on the same draws, in the pinned image."""
    output = scratch / "concrete.csv"
    if not output.exists():
        (scratch / "r-checkpoints").mkdir(exist_ok=True)
        REFERENCE.run(
            HERE,
            scratch / "samples.csv.gz",
            scratch / "truth.csv",
            output,
            cores=cores,
            env={
                "CLEVERLY_R_SEEDS": "/work/seeds.csv",
                "CLEVERLY_CHECKPOINT": "/work/r-checkpoints",
            },
        )
    rows = phase.read_reference(output)
    recorded = failures_path(output)
    failures = pd.read_csv(recorded) if recorded.exists() else pd.DataFrame()
    if len(failures):
        failures.insert(0, "implementation", phase.REFERENCE)
    return rows, failures


def carry_reference(
    sha: str, replicates: int, directory: Path = HERE
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """The ``concrete`` rows, failures and reference block of the committed run ``sha``.

    Refuses unless ``directory/manifest.json`` has the digest ``sha``, every artifact it names
    has its recorded digest, and its declaration, reference-source and :data:`DRAW_MODULES`
    digests equal the current ones.  The rows and failures of replicates at or above ``replicates`` are left out, so a
    smoke run carries the prefix it fits.
    """
    path = directory / "manifest.json"
    if not path.exists():
        raise SystemExit(f"--carry-reference: {path} does not exist")
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != sha:
        raise SystemExit(
            f"--carry-reference: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} "
            f"has sha256 {found}, not {sha}; the committed run is not the one named"
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"--carry-reference: {name} does not match the carried manifest")
    if manifest["declaration"] != json.loads(json.dumps(phase.declaration())):
        raise SystemExit("--carry-reference: the phase's declaration changed since the carried run")
    current = reference_hashes(ROOT / name for name in phase.REFERENCE_SOURCES)
    if manifest["reference_sha256"] != current:
        changed = sorted(
            name for name in current if manifest["reference_sha256"].get(name) != current[name]
        )
        raise SystemExit(
            f"--carry-reference: the reference sources changed since the carried run ({changed}); "
            "run the reference instead"
        )
    recorded_modules = manifest.get("study_module_sha256", {})
    moved = [
        name
        for name in DRAW_MODULES
        if recorded_modules.get(name) != hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    ]
    if moved:
        raise SystemExit(
            f"--carry-reference: {', '.join(moved)} changed since the carried run, so the "
            "current draws need not be the ones concrete fitted; run the reference instead"
        )
    rows = read_rows(directory / "replicates.parquet")
    rows = rows[(rows["implementation"] == phase.REFERENCE) & (rows["replicate"] < replicates)]
    failures = pd.DataFrame()
    if "failures.csv" in manifest["sha256"]:
        recorded = pd.read_csv(directory / "failures.csv")
        recorded = recorded[recorded["implementation"] == phase.REFERENCE]
        inside = [
            all(int(r) < replicates for r in str(value).split(";"))
            for value in recorded["replicates"]
        ]
        failures = recorded[inside].reset_index(drop=True)
    block = {**manifest["generated_with"]["reference"], "carried_from": sha}
    return rows.loc[:, list(phase.PHASE_COLUMNS)].reset_index(drop=True), failures, block


def live_reference(scratch: Path, cores: int) -> dict[str, Any]:
    """The ``generated_with.reference`` block of a run that ran ``concrete`` itself."""
    versions_file = scratch / "concrete-versions.txt"
    return {
        **phase.declaration()["reference"],
        "image_content": image_content(phase.IMAGE),
        "versions": (
            versions_file.read_text(encoding="utf-8").splitlines() if versions_file.exists() else []
        ),
        "r_cores": cores,
    }


def publish(
    scratch: Path, rows: pd.DataFrame, failures: pd.DataFrame, reference: dict[str, Any]
) -> Path:
    """The phase's artifacts and manifest, under ``SCRATCH/artifacts``.

    ``reference`` is the ``generated_with.reference`` block: :func:`live_reference`'s, or the
    carried one of :func:`carry_reference`.
    """
    artifacts = scratch / "artifacts"
    shutil.rmtree(artifacts, ignore_errors=True)
    artifacts.mkdir()
    written = [artifacts / "replicates.parquet"]
    write_rows(rows, written[0])
    for name, table in phase.tables(rows).items():
        write_csv(table, artifacts / name)
        written.append(artifacts / name)
    if len(failures):
        write_csv(failures, artifacts / "failures.csv")
        written.append(artifacts / "failures.csv")
    manifest: dict[str, Any] = {
        "declaration": dict(phase.declaration()),
        "generated_with": {
            "subject": {"implementation": phase.SUBJECT, **provenance()},
            "reference": reference,
        },
        "reference_sha256": reference_hashes(ROOT / name for name in phase.REFERENCE_SOURCES),
        "study_module_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in phase.MODULES
        },
        "sha256": hashes(written),
    }
    text = json.dumps(manifest, indent=2, sort_keys=True) + NEWLINE
    (artifacts / "manifest.json").write_bytes(text.encode("utf-8"))
    return artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=max(1, available_cores() - 1))
    parser.add_argument("--r-cores", type=int, help="concrete's workers (default: cores - 1)")
    parser.add_argument("--replicates", type=int, default=phase.REPLICATES)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument(
        "--carry-reference",
        metavar="SHA256",
        help="carry the concrete side from the committed run whose manifest has this sha256",
    )
    options = parser.parse_args(argv)
    if options.carry_reference is not None and options.r_cores is not None:
        parser.error("--r-cores runs concrete, which --carry-reference does not")
    if options.r_cores is None:
        options.r_cores = max(1, available_cores() - 1)
    scratch = options.output.resolve()
    if scratch.is_relative_to(ROOT.resolve()):
        parser.error("--output is a scratch directory outside the repository")
    if options.publish and options.replicates != phase.REPLICATES:
        parser.error(f"a published run fits the declared {phase.REPLICATES} replicates")
    carried = options.carry_reference
    if carried is not None:
        # Before anything is drawn or fitted, and before --publish can replace the committed run.
        reference_rows, reference_failures, reference = carry_reference(carried, options.replicates)
    scratch.mkdir(parents=True, exist_ok=True)
    claim(scratch, options.replicates, carried)
    write_inputs(scratch, options.replicates)
    python_rows, python_failures = fit_python(scratch, options.replicates, options.jobs)
    if carried is None:
        reference_rows, reference_failures = run_reference(scratch, options.r_cores)
        reference = live_reference(scratch, options.r_cores)
    rows = pd.concat([python_rows, reference_rows], ignore_index=True)
    rows = rows.sort_values(["scenario", "replicate", "implementation", "estimand"], kind="stable")
    failures = pd.concat([python_failures, reference_failures], ignore_index=True)
    gaps = coverage_gaps(rows, failures, options.replicates)
    if gaps:
        raise SystemExit(f"{len(gaps)} declared fits have neither rows nor a failure: {gaps[:10]}")
    artifacts = publish(scratch, rows.reset_index(drop=True), failures, reference)
    print(phase.tables(rows)["verdicts.csv"].to_string(index=False))
    if options.publish:
        # A file an earlier publish left (a failures.csv, say) must not outlive this one.
        for path in HERE.iterdir():
            if path.is_file() and path.suffix not in (".py", ".R"):
                path.unlink()
        for name in (*phase.TABLES, "replicates.parquet", "failures.csv", "manifest.json"):
            if (artifacts / name).exists():
                shutil.copy2(artifacts / name, HERE / name)
        print(f"copied the artifacts into {HERE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
