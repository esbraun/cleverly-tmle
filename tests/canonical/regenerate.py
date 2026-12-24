"""The regeneration driver every registered study shares.

A study's own ``regenerate.py`` says which study it is and how to reach its reference
implementation, and nothing else.  The sequence -- draw, fit, run the reference on the same
rows, validate the replicate contract, write six artefacts and a manifest, then refuse the run
if any gate failed -- is identical for every one of them, and it was written out seven times
before this file existed.  The costly consequence was not the duplication itself: it was that a
fix landed in the copy the author happened to be in.  The survival study's copy grew a
zero-row property fallback for smoke runs and an empty-frame guard on the failure query, and
the end-of-study copy it was cloned from still lacked both.

Three shapes have to fit through one driver, so they are declared rather than branched on:

* **A mounted runner.**  The ``ltmle`` studies bind their reference sources at ``/fixture`` and
  pass the script as an argument, so the image carries only the packages.  Related studies can
  share a Docker context while retaining separate runners and artifact directories.
* **A baked runner.**  The ``tmle3`` and ``ctmle`` studies ``COPY`` the script into the image
  and name it in the ``ENTRYPOINT``, so the container takes only the three data paths.
* **No reference at all.**  ``cvtmle_fold`` compares against nothing, because no maintained
  package ships its construction.  It writes a valid *empty* equivalence artefact rather than a
  surrogate comparison, and its ``draw_and_fit`` returns rows directly instead of the
  ``(samples, truths, rows)`` triple a paired study has to hand to R.

RM39 made a run resumable.  Every run keeps its scratch in a persistent directory keyed by a
*resume key*: the declaration, the code, the reference sources, the inputs and the Python
versions.  An R reference checkpoints each group in the Docker volume ``cleverly-cache``, and
a rerun with the same key reuses the Python phase, the calibration and every finished group.
A container killed whole is run again once with half the workers.

RM39 part a2 made a reference fitting failure cost one group, and part b makes a ``cleverly``
fit failure in the Python phase cost one replicate (``tests/studies/evidence/replication.py``).
Under :func:`main`, each Python replicate is checkpointed under ``<scratch>/checkpoints``.  Both
sides' records reach ``failures.csv``, and ``tests/studies/evidence/failures.py`` accounts for
them.  Every other error is fatal.
"""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import dataclasses
import enum
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd

from tests.parallel import available_cores
from tests.studies.evidence import failures, parity, property_failures, replication
from tests.studies.evidence.checkout import refuse_partial
from tests.studies.evidence.comparison import empty_equivalence, equivalence
from tests.studies.evidence.manifest import (
    read_rows,
    remove_row_file,
    row_file_exists,
    row_parts,
    spool_rows,
    study_module_hashes,
    write_csv,
    write_manifest,
    write_rows,
    write_spooled_rows,
)
from tests.studies.evidence.performance import independent_performance_tests, summarize
from tests.studies.evidence.properties import REPLICATE_COLUMNS as PROPERTY_COLUMNS
from tests.studies.evidence.registry import ROOT, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, validate_replicates
from tests.studies.evidence.seeds import reference_seed

#: Every published artefact, in the order the manifest hashes them.
ARTIFACT_NAMES = (
    "replicates.parquet",
    "summary.csv",
    "equivalence.csv",
    "performance-tests.csv",
    "property-replicates.parquet",
    "properties.csv",
)

#: The property record of a ``record_kind="moments"`` study, in place of
#: ``property-replicates.parquet`` (X54 (l) plan 5.7).
MOMENT_RECORD_FILES = (
    "property-moments.parquet",
    "property-audit-rows.parquet",
    "property-replacements.csv",
)


def artifact_names_of(record: StudyRecord) -> tuple[str, ...]:
    """The published artefacts of ``record``: :data:`ARTIFACT_NAMES`, a moments record's
    :data:`MOMENT_RECORD_FILES` in place of its property rows."""
    if record.record_kind == "moments":
        names = tuple(n for n in ARTIFACT_NAMES if n != "property-replicates.parquet")
        return (*names, *MOMENT_RECORD_FILES)
    return ARTIFACT_NAMES


#: Artefacts a run writes only when a comparator failure exists (RM39 part a2): the records and
#: their accounting.  A run with no failure writes neither, so its artefact set is unchanged.
OPTIONAL_ARTIFACT_NAMES = (failures.FAILURES, failures.ACCOUNTING)

#: Artefacts the property phase writes only when a property fit recorded a failure (RM39
#: part b2): its records and their accounting.
PROPERTY_FAILURE_FILES = (
    property_failures.PROPERTY_FAILURES,
    property_failures.PROPERTY_ACCOUNTING,
    property_failures.PROPERTY_WITNESSES,
)

#: Columns the reference writes as text and the schema requires as numbers.
_TEXT_COLUMNS = frozenset({"implementation", "scenario", "estimand", "inference_scale"})

#: The R harness every mounted runner sources.  Its bytes are part of every R resume key.
HARNESS = ROOT / "tests" / "canonical" / "study_harness.R"

#: The Docker volume that holds the checkpoint leaves of every R reference run.
VOLUME = "cleverly-cache"

#: What the scratch directory reuses across runs, and so what the resume key must cover.
#: ``python-phase.json`` is written last and names the files the phase wrote, so a phase
#: interrupted while writing is not reused.
_PYTHON_CACHE = (
    "python-phase.json",
    "samples.csv.gz",
    "truth.csv",
    "python-rows.csv.gz",
    "python-failures.csv",
)

#: The per-replicate checkpoints of the Python phase, under the scratch directory.
CHECKPOINTS = "checkpoints"

#: Exit codes of an R reference container.  3 is the harness's "a rerun resumes" stop; 137 is
#: a container killed whole, by the kernel or by Docker.
EXIT_RESUMABLE = 3
EXIT_KILLED = (137, -9)

#: A runner that fits through one of these reaches calibration.  A probe that sources the
#: harness only for its argument check fits inline, so it gets no calibration run.
_CALIBRATES = re.compile(r"\bstudy_(?:fitter|stream|calibrate)\(")

#: Lines a declared run records in its ``run.log``.  :func:`main` fills it, and
#: ``declared_run.publish_run`` hands each line to ``run_log`` as a note.
RUN_NOTES: list[str] = []


@dataclass(frozen=True)
class Reference:
    """How to run one study's canonical comparator, and what to hash as its provenance.

    ``mount_runner`` picks between the two container conventions.  ``False`` is the baked form:
    the image's ``ENTRYPOINT`` already names the script, so the container is handed only the
    three data paths.  ``True`` binds ``runner_root`` read-only at ``/fixture`` and passes the
    script as the first argument.  The root defaults to the study directory.

    ``extra_files`` are further reference sources whose bytes belong in the manifest. Examples
    include a sourced adapter, a requirement lock, or a second diagnostic runner.
    """

    image: str
    runner: str
    mount_runner: bool = False
    extra_files: tuple[str, ...] = ()
    #: Optional shared Docker context.  The cross-fitted longitudinal studies use one
    #: digest-pinned ``lmtp`` image while keeping separate runners and artefact directories.
    build_context: Path | None = None
    #: Optional root mounted at ``/fixture``.  ``runner`` and ``extra_files`` are relative
    #: to this root when supplied; existing studies continue to resolve them from ``here``.
    runner_root: Path | None = None
    #: Program that executes a mounted runner. Existing R studies retain the historical default.
    interpreter: str = "Rscript"
    #: Group ids (``g000000007``) that calibration fits besides the first group of each
    #: scenario, because the runner knows they are the heaviest.
    calibration_groups: tuple[str, ...] = ()
    #: A floor on the measured per-worker memory, in MB.
    worker_memory_mb: float | None = None
    #: ``(factor, share, reason)`` in place of the harness defaults 1.25 and 0.85.
    memory_override: tuple[float, float, str] | None = None
    #: ``(image, context)`` of the image this one is built ``FROM``, built first.  Its
    #: Dockerfile is a reference source, and the image content key covers its layers.
    base: tuple[str, Path] | None = None

    def files(self, here: Path) -> list[Path]:
        context = self.build_context or here
        root = self.runner_root or here
        return [
            *((self.base[1] / "Dockerfile",) if self.base is not None else ()),
            context / "Dockerfile",
            root / self.runner,
            *(root / name for name in self.extra_files),
        ]

    def run(
        self,
        here: Path,
        samples: Path,
        truths: Path,
        output: Path,
        *,
        cores: int,
        runner: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        """Run the comparator on ``samples`` and write its rows to ``output``.

        Inside :func:`main` an R reference runs resumably (:func:`_run_resumable`).  A direct
        call, or a reference with another interpreter, runs the container once.
        """
        context = self.build_context or here
        root = self.runner_root or here
        selected_runner = self.runner if runner is None else runner
        if runner is not None and runner not in self.extra_files:
            raise ValueError(f"alternate reference runner {runner!r} is not in extra_files")
        if runner is not None and not self.mount_runner:
            raise ValueError("an alternate reference runner requires mount_runner=True")
        # A failure file left by an earlier run in the same scratch would read as this run's.
        failures_path(output).unlink(missing_ok=True)
        if self.base is not None:
            build_image(*self.base)
        build_image(self.image, context)
        active = _ACTIVE.get()
        if active is not None and self.interpreter == "Rscript":
            _run_resumable(
                self, active, here, samples, truths, output, cores, selected_runner, env or {}
            )
            return
        subprocess.run(
            _docker_command(self, root, samples, truths, output, selected_runner, cores, env),
            check=True,
        )


def failures_path(output: Path) -> Path:
    """Where the harness writes a reference run's failure records, beside its rows."""
    return output.with_name(f"{output.stem}.failures.csv")


# One thread per BLAS or OpenMP pool.  The R harness forks ``cores`` workers, so each worker
# must stay single-threaded; otherwise OpenBLAS starts one pool per worker and the container
# uses several times ``cores`` (21 cores at ``CLEVERLY_R_CORES=3`` for the lmtp image).
THREAD_CAPS = dict.fromkeys(
    (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ),
    "1",
)


#: The environment variable whose value a reference container gets as ``docker run --memory``.
DOCKER_MEMORY_ENV = "CLEVERLY_DOCKER_MEMORY"


def _docker_command(
    reference: Reference,
    root: Path,
    samples: Path,
    truths: Path,
    output: Path,
    runner: str,
    cores: int,
    env: Mapping[str, str] | None,
    *,
    extra: tuple[str, ...] = (),
) -> list[str]:
    mounts = ["-v", f"{samples.parent.resolve()}:/work"]
    arguments: list[str] = []
    if reference.mount_runner:
        mounts += ["-v", f"{root.resolve()}:/fixture:ro"]
        arguments.append(f"/fixture/{runner}")
    entrypoint = ["--entrypoint", reference.interpreter] if reference.mount_runner else []
    variables = {
        **THREAD_CAPS,
        "CLEVERLY_REFERENCE_CORES": str(cores),
        "CLEVERLY_R_CORES": str(cores),
        **(env or {}),
    }
    flags = [part for name, value in variables.items() for part in ("-e", f"{name}={value}")]
    # A container memory limit, for a host that must leave memory to other work.  The harness
    # reads the limit from its cgroup and sizes its workers to it; no result depends on it.
    memory = os.environ.get(DOCKER_MEMORY_ENV, "")
    return [
        "docker",
        "run",
        "--rm",
        "--cpus",
        str(max(cores, 1)),
        *(("--memory", memory) if memory else ()),
        *extra,
        *flags,
        *mounts,
        *entrypoint,
        reference.image,
        *arguments,
        f"/work/{samples.name}",
        f"/work/{truths.name}",
        f"/work/{output.name}",
    ]


# ---- the resume key -------------------------------------------------------------------------


def canonical(value: Any) -> Any:
    """``value`` as plain JSON data, so equal declarations hash equal in every process.

    A ``Path`` inside the repository becomes its posix path relative to the root, so two
    checkouts of one commit agree.  Any type not listed raises, rather than hashing a ``repr``
    that can carry a memory address.
    """
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, enum.Enum):
        return canonical(value.value)
    if isinstance(value, Path):
        resolved = value.resolve()
        if resolved.is_relative_to(ROOT.resolve()):
            return resolved.relative_to(ROOT.resolve()).as_posix()
        return resolved.as_posix()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: canonical(getattr(value, item.name)) for item in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): canonical(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, set | frozenset):
        return sorted((canonical(item) for item in value), key=lambda item: json.dumps(item))
    if isinstance(value, tuple | list):
        return [canonical(item) for item in value]
    if callable(value):
        return f"{value.__module__}.{value.__qualname__}"
    raise TypeError(f"no canonical form for {type(value).__name__}: {value!r}")


def digest(value: Any) -> str:
    """The sha256 of ``value``'s canonical JSON."""
    text = json.dumps(canonical(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def declaration_hash(record: StudyRecord) -> str:
    """The declared study, without where its artefacts go.

    ``artifacts`` is the run's ``--output``.  A declared run resumed into a new empty output
    is the same run, so the output path is not part of the key.
    """
    declared = canonical(record)
    declared.pop("artifacts", None)
    if not declared.get("scenario_n"):
        # A single-size study keeps the key it had before per-scenario sizes existed.
        declared.pop("scenario_n", None)
    return digest(declared)


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def content_sha(path: Path) -> str:
    """The sha256 of a file's content, decompressed when it is a gzip archive.

    A gzip header carries a timestamp, so the archive bytes of two equal tables can differ.
    """
    sha = hashlib.sha256()
    # Streamed: a reference-only archive of the long-horizon studies runs to tens of GB, which
    # must not be decompressed into memory to be hashed.  The digest is the same either way.
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            sha.update(block)
    return sha.hexdigest()


def _git_bytes(*arguments: str) -> bytes:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, check=True, timeout=120
    ).stdout


def git_state() -> dict[str, Any]:
    """HEAD and the tree's state.  A dirty tree adds the digest of its diff and new files."""
    head = _git_bytes("rev-parse", "HEAD").decode().strip()
    status = _git_bytes("status", "--porcelain", "--untracked-files=all").decode()
    state: dict[str, Any] = {"head": head, "clean": status == ""}
    if status:
        untracked = sorted(line[3:] for line in status.splitlines() if line.startswith("?? "))
        state["dirty"] = digest(
            {
                "diff": hashlib.sha256(_git_bytes("diff", "HEAD", "--binary")).hexdigest(),
                "untracked": {
                    name: _file_sha(ROOT / name) for name in untracked if (ROOT / name).is_file()
                },
            }
        )
    return state


def python_versions() -> dict[str, str]:
    """The Python side's versions, as ``generated_with.subject`` records them."""
    import platform

    import numpy
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _declared_sizes(record: StudyRecord, n: int) -> dict[str, int]:
    """The per-scenario sizes a run at ``n`` records: the declared ones, or none on an override.

    ``--n`` other than the declared size runs every scenario at that size
    (:meth:`StudyRecord.sizes`), so the run records no per-scenario sizes.
    """
    return dict(record.scenario_n) if n == record.n else {}


def reference_environment(study: ModuleType) -> dict[str, str]:
    """The study's declared reference inputs read from the environment, defaults filled in.

    A study module's ``REFERENCE_ENVIRONMENT`` maps a variable to its default.  Each one changes
    what the comparator fits (X59's declared mutation and learner), so its value enters the
    resume key, the reference-input stamp, the container's environment and the manifest.
    """
    declared = getattr(study, "REFERENCE_ENVIRONMENT", None) or {}
    return {
        name: os.environ.get(name) or str(default) for name, default in sorted(declared.items())
    }


def run_key(record: StudyRecord, environment: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The resume-key fields known before the Python phase draws anything."""
    return {
        "declaration": declaration_hash(record),
        "git": git_state(),
        "n": record.n,
        **({"scenario_n": dict(sorted(record.scenario_n.items()))} if record.scenario_n else {}),
        **({"reference_environment": dict(environment)} if environment else {}),
        "replicates": record.replicates,
        "versions": python_versions(),
    }


def _repository_name(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(ROOT.resolve()):
        return resolved.relative_to(ROOT.resolve()).as_posix()
    return resolved.as_posix()


def leaf_key(
    reference: Reference, key: Mapping[str, Any], here: Path, samples: Path, truths: Path
) -> dict[str, Any]:
    """Every resume-key field of one reference run, except the image content.

    The seeds file is not listed: it is a function of the declaration and the runner name,
    which the key holds.  The group-id list is not listed: it is a function of the runner and
    the samples, which the key holds too.
    """
    files = [*reference.files(here)]
    if reference.interpreter == "Rscript":
        files.append(HARNESS)
    return {
        **key,
        "reference": {_repository_name(path): _file_sha(path) for path in files},
        "samples": content_sha(samples),
        "truth": content_sha(truths),
    }


def runs_root() -> Path:
    """Where each run's scratch directory lives, outside the repository."""
    local = os.environ.get("LOCALAPPDATA")
    base = Path(local) if local else Path.home() / ".cache"
    return base / "cleverly" / "runs"


@dataclass
class RunContext:
    """One driver run: its key, its scratch and what it touched in the volume."""

    record: StudyRecord
    key: dict[str, Any]
    scratch: Path
    default_scratch: bool
    fresh: bool = False
    keep: bool = False
    completed: bool = False
    #: ``(image, /cache/<slug>/<key12>)`` of each R run, for cleanup.
    volume_keys: list[tuple[str, str]] = field(default_factory=list)
    cleared: set[str] = field(default_factory=set)


_ACTIVE: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar(
    "cleverly_regenerate_run", default=None
)


# ---- the host lock --------------------------------------------------------------------------


def process_alive(pid: int) -> bool:
    """Whether ``pid`` is a live process on this host.

    ``os.kill(pid, 0)`` is the POSIX check, but on Windows signal 0 is ``CTRL_C_EVENT``, so
    there the process is opened and its exit code read instead.
    """
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return kernel.GetLastError() == 5  # ERROR_ACCESS_DENIED: it exists
        try:
            code = ctypes.c_ulong()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextlib.contextmanager
def host_lock(scratch: Path) -> Iterator[None]:
    """Hold ``scratch/_lock`` for one driver run; a second driver on the same key refuses.

    A lock whose holder is a dead process on this host is reported and removed.
    """
    lock = scratch / "_lock"
    host = socket.gethostname()
    for _ in range(2):
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            held = dict(
                line.split("=", 1)
                for line in lock.read_text(encoding="utf-8").splitlines()
                if "=" in line
            )
            pid = int(held.get("pid", "0") or 0)
            if held.get("host") == host and not process_alive(pid):
                print(f"removed the lock of a dead driver (pid {pid}) on {lock}", flush=True)
                lock.unlink(missing_ok=True)
                continue
            raise RuntimeError(
                f"refused: another driver holds {lock}: pid {pid} on {held.get('host')} "
                f"since {held.get('start')}"
            ) from None
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(
                f"pid={os.getpid()}\nhost={host}\nstart={time.strftime('%Y-%m-%dT%H:%M:%S')}\n"
            )
        break
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


# ---- the resumable R run --------------------------------------------------------------------


def _docker_text(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *arguments], capture_output=True, text=True)


def build_image(image: str, context: Path) -> None:
    """Build ``image`` from ``context`` without the default build attestations.

    BuildKit's default provenance attestation records the build itself, so it gives a rebuild
    from cached layers a new image ID and leaves the earlier image dangling.  The resume key
    does not depend on it (:func:`image_content`); turning it off keeps the tag on one image.
    """
    env = {**os.environ}
    env.setdefault("BUILDX_NO_DEFAULT_ATTESTATIONS", "1")
    subprocess.run(["docker", "build", "-t", image, str(context)], check=True, env=env)


def image_content(image: str) -> str | None:
    """A digest of what a container of ``image`` runs, or ``None`` when Docker has no such image.

    It hashes the platform, the layer chain (``RootFS``: the uncompressed digest of each
    filesystem layer, in order) and the run configuration (``Config``: environment,
    entrypoint, command, user, working directory).  Two images with equal digests run the same
    files under the same settings.  The image ID is not used: under the containerd image store
    it is the digest of a manifest list that also holds build attestations, so it changes on
    every rebuild of identical content.  The build date and history are left out for the same
    reason; neither reaches a container.
    """
    completed = _docker_text("image", "inspect", "--format", "{{json .}}", image)
    if completed.returncode != 0:
        return None
    held = json.loads(completed.stdout)
    content = {
        "platform": [held.get("Os"), held.get("Architecture"), held.get("Variant")],
        "rootfs": held.get("RootFS"),
        "config": held.get("Config"),
    }
    return "content:" + digest(content)


def clear_stopped_container(name: str) -> None:
    """Remove a stopped container left by a whole-container kill; refuse a running one.

    The name is the container lock: Docker refuses a second live container of one name.
    """
    completed = _docker_text("inspect", "--format", "{{.State.Running}}", name)
    if completed.returncode != 0:
        return
    if completed.stdout.strip() == "true":
        raise RuntimeError(f"refused: container {name} is running this key already")
    _docker_text("rm", "--force", name)
    print(f"removed the stopped container {name}", flush=True)


def read_state(path: Path) -> dict[str, str]:
    """The ``key=value`` state file the harness writes, or an empty mapping."""
    if not path.exists():
        return {}
    return dict(
        line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line
    )


def write_seeds(path: Path, record: StudyRecord, runner_stem: str) -> None:
    """One seed per ``(scenario, replicate)`` and per ``("*", replicate)``, all below 2^31."""
    rows = [
        {
            "scenario": scenario,
            "replicate": replicate,
            "seed": reference_seed(record, runner_stem, scenario, replicate),
        }
        for replicate in range(record.replicates)
        for scenario in (*record.scenarios, "*")
    ]
    write_csv(pd.DataFrame(rows, columns=["scenario", "replicate", "seed"]), path)


def _calibrate(
    reference: Reference,
    run: Any,
    work: Path,
    leaf: str,
    key12: str,
    *,
    cores: int,
    replicate_lines: int | None = None,
) -> dict[str, str]:
    """Run calibration once per key, and return the memory variables for the real run.

    A streamed run (``replicate_lines`` given) calibrates on a read of
    :data:`CALIBRATION_REPLICATES` replicates, and :func:`stream_plan` sizes the real run's
    read chunk and its per-worker cost from that measurement.
    """
    calibration = work / f"{leaf}.calibration.json"
    stamp = work / f"{leaf}.calibration.key"
    extra = {"CLEVERLY_HARNESS_CALIBRATE": "1"}
    expected = key12
    if replicate_lines is not None:
        extra[CHUNK_LINES_ENV] = str(CALIBRATION_REPLICATES * replicate_lines)
        expected = f"{key12} chunk {extra[CHUNK_LINES_ENV]}"
    if not (calibration.exists() and stamp.exists() and stamp.read_text().strip() == expected):
        calibration.unlink(missing_ok=True)
        code = run(extra)
        if code != 0 or not calibration.exists():
            raise RuntimeError(
                f"the calibration run of {leaf} exited {code} and wrote no calibration file"
            )
        stamp.write_text(expected + "\n", encoding="utf-8", newline="\n")
    else:
        print(f"reusing the calibration of {leaf}", flush=True)
    measured = json.loads(calibration.read_text(encoding="utf-8"))
    heaviest = max(measured["groups"], key=lambda group: group["per_worker"])
    declared = reference.worker_memory_mb or 0.0
    factor, share = HARNESS_FACTOR, HARNESS_SHARE
    if reference.memory_override is not None:
        factor, share = float(reference.memory_override[0]), float(reference.memory_override[1])
    cost = float(heaviest["per_worker"])
    note = ""
    chunk: int | None = None
    if replicate_lines is not None:
        chunk, cost = stream_plan(
            cost,
            float(measured["parent_private_mb"]),
            calibration_available(measured["memory"]),
            cores,
            factor=factor,
            share=share,
        )
        note = f"; planned {cost:.0f} MB per worker for a read of {chunk} replicates"
    per_worker = max(cost, float(declared))
    variables = {
        "CLEVERLY_R_WORKER_MB": f"{per_worker:.0f}",
        "CLEVERLY_R_WORKER_BASIS": "declared" if declared > cost else "measured",
        "CLEVERLY_R_MEASURED": (
            f"group {heaviest['id']}: peak_growth {heaviest['peak_growth']:.0f} MB, "
            f"private_after_gc {heaviest['private_after_gc']:.0f} MB, "
            f"per_worker {heaviest['per_worker']:.0f} MB{note}"
        ),
        "CLEVERLY_R_DECLARED_MB": "none" if not declared else f"{declared:.0f}",
    }
    if chunk is not None and replicate_lines is not None:
        variables[CHUNK_LINES_ENV] = str(chunk * replicate_lines)
    if reference.memory_override is not None:
        reason = reference.memory_override[2]
        variables["CLEVERLY_R_MEMORY_FACTOR"] = repr(factor)
        variables["CLEVERLY_R_MEMORY_SHARE"] = repr(share)
        variables["CLEVERLY_R_MEMORY_REASON"] = reason
        print(f"memory override for {leaf}: factor {factor}, share {share}: {reason}", flush=True)
    return variables


#: ``study_worker_plan``'s defaults (study_harness.R): planned memory per worker is the
#: measured cost times the factor, and the workers may take the share of what is available.
HARNESS_FACTOR = 1.25
HARNESS_SHARE = 0.85
#: The replicates a streamed run's calibration read holds: the one it fits and the one it
#: carries (``study_stream``).
CALIBRATION_REPLICATES = 2


def harness_workers(
    cores: int,
    per_worker_mb: float,
    available_mb: float,
    *,
    factor: float = HARNESS_FACTOR,
    share: float = HARNESS_SHARE,
) -> int:
    """``study_worker_plan``'s count: ``min(cores, floor(share x available / (factor x cost)))``."""
    if per_worker_mb <= 0.0:
        return max(1, int(cores))
    affordable = math.floor(share * available_mb / (factor * per_worker_mb))
    return max(1, min(int(cores), affordable))


def calibration_available(memory: Mapping[str, float | None]) -> float:
    """The memory a calibration file says is available, under the cgroup limit when one is set."""
    available = float(memory["available"] or 0.0)
    limit, current = memory.get("limit"), memory.get("current")
    if limit is not None and current is not None:
        available = min(available, float(limit) - float(current))
    return available


def stream_plan(
    per_worker_mb: float,
    parent_mb: float,
    available_mb: float,
    cores: int,
    *,
    factor: float = HARNESS_FACTOR,
    share: float = HARNESS_SHARE,
) -> tuple[int, float]:
    """The read chunk, in replicates, and the per-worker cost to plan it with.

    ``per_worker_mb`` and ``parent_mb`` are a calibration's measurements on a read of
    :data:`CALIBRATION_REPLICATES` replicates.  A forked worker's private memory holds its
    copy of the parent heap, which grows with the replicates a read holds (the read's lines,
    its frame and its groups); the rest of the cost is the fit's.  A read of ``c`` replicates
    holds at most ``c + 1`` (the carried one), so the parent is bounded by
    ``parent_mb x (c + 1) / 2``, the whole parent scaled, its fixed part included.  The chunk is
    the smallest ``c`` that keeps the most workers busy, ``min(c, workers(c))``: a chunk above
    the worker count fits in two rounds, and a heavier read costs every worker its copy.
    """
    fit = max(per_worker_mb - parent_mb, 0.0)
    best: tuple[int, int, float] | None = None
    for chunk in range(1, max(int(cores), 1) + 1):
        held = max(chunk + 1, CALIBRATION_REPLICATES) / CALIBRATION_REPLICATES
        cost = max(fit + parent_mb * held, per_worker_mb)
        busy = min(chunk, harness_workers(cores, cost, available_mb, factor=factor, share=share))
        if best is None or busy > best[0]:
            best = (busy, chunk, cost)
    assert best is not None
    return best[1], best[2]


def _run_resumable(
    reference: Reference,
    context: RunContext,
    here: Path,
    samples: Path,
    truths: Path,
    output: Path,
    cores: int,
    runner: str,
    env: Mapping[str, str],
) -> None:
    """One R reference run with a checkpoint leaf, a calibration and the exit table."""
    work = samples.parent.resolve()
    stem = Path(runner).stem
    leaf = f"{stem}__{output.stem}"
    fields = leaf_key(reference, context.key, here, samples, truths)
    key12 = digest(fields)[:12]
    image = image_content(reference.image)
    meta = work / f"{leaf}.meta.json"
    meta.write_text(
        json.dumps({**canonical(fields), "image": image, "leaf": leaf}, sort_keys=True, indent=1)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    write_seeds(work / f"{leaf}.seeds.csv", context.record, stem)
    slug = context.record.slug
    key_directory = f"/cache/{slug}/{key12}"
    if context.fresh and key_directory not in context.cleared:
        clear_volume(reference.image, key_directory)
        context.cleared.add(key_directory)
    context.volume_keys.append((reference.image, key_directory))
    checkpoint = f"{key_directory}/{leaf}"
    state = work / f"{leaf}.state"
    name = f"cleverly-{slug}-{key12}-{leaf}".lower()
    base = {
        "CLEVERLY_CHECKPOINT": checkpoint,
        "CLEVERLY_R_META": f"/work/{meta.name}",
        "CLEVERLY_R_SEEDS": f"/work/{leaf}.seeds.csv",
        "CLEVERLY_R_STATE": f"/work/{state.name}",
        "CLEVERLY_R_CALIBRATION": f"/work/{leaf}.calibration.json",
        "CLEVERLY_R_CALIBRATION_GROUPS": ",".join(reference.calibration_groups),
        **env,
    }
    root = reference.runner_root or here

    def run(extra: Mapping[str, str]) -> int:
        clear_stopped_container(name)
        state.unlink(missing_ok=True)
        command = _docker_command(
            reference,
            root,
            samples,
            truths,
            output,
            runner,
            cores,
            {**base, **extra},
            extra=("--init", "--name", name, "-v", f"{VOLUME}:/cache"),
        )
        return subprocess.run(command).returncode

    source = (root / runner).read_text(encoding="utf-8")
    lines = env.get(REPLICATE_LINES_ENV)
    memory = (
        _calibrate(
            reference,
            run,
            work,
            leaf,
            key12,
            cores=cores,
            replicate_lines=None if lines is None else int(lines),
        )
        if _CALIBRATES.search(source)
        else {}
    )
    cap: int | None = None
    for attempt in (1, 2):
        variables = dict(memory)
        if cap is not None:
            variables["CLEVERLY_R_WORKER_CAP"] = str(cap)
        code = run(variables)
        held = read_state(state)
        if "reused" in held:
            RUN_NOTES.append(f"resumed from {checkpoint}, reused {held['reused']} groups")
        memory_line = f"MemAvailable {held.get('mem_available_mb', 'unknown')} MB"
        if code == 0:
            stamp = output.with_name(f"{output.name}.key")
            stamp.write_text(f"{key12}\n{image}\n", encoding="utf-8", newline="\n")
            return
        if code == EXIT_RESUMABLE:
            raise RuntimeError(
                f"the reference stopped: {held.get('stop', 'see its output')}. "
                f"A rerun resumes from {checkpoint}"
            )
        if code in EXIT_KILLED and attempt == 1:
            workers = int(held.get("workers", cores) or cores)
            cap = max(1, workers // 2)
            print(
                f"container killed: {memory_line}, last workers {workers}; "
                f"running it again with CLEVERLY_R_WORKER_CAP={cap}",
                flush=True,
            )
            continue
        if code in EXIT_KILLED:
            raise RuntimeError(
                f"container killed twice, rerun to resume; {memory_line}; "
                f"checkpoints are kept in {checkpoint}"
            )
        raise RuntimeError(
            f"the reference container exited {code}: {held.get('stop', 'see its output')}. "
            f"Checkpoints are kept in {checkpoint}"
        )


def clear_volume(image: str, key_directory: str) -> None:
    """Delete one key directory in the volume, never the volume, with an image already here."""
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{VOLUME}:/cache",
            "--entrypoint",
            "rm",
            image,
            "-rf",
            key_directory,
        ],
        check=True,
    )


def cleanup(context: RunContext) -> None:
    """Delete what a finished run keeps, or print where a declared run keeps it."""
    keys = sorted(set(context.volume_keys))
    if context.keep:
        for _, key_directory in keys:
            print(f"kept the volume key {VOLUME}:{key_directory} for audit", flush=True)
        print(f"kept the host scratch {context.scratch} for audit", flush=True)
        return
    for image, key_directory in keys:
        clear_volume(image, key_directory)
    if context.default_scratch:
        shutil.rmtree(context.scratch, ignore_errors=True)


# ---- the driver -----------------------------------------------------------------------------


@dataclass
class _Phase:
    """The Python side's output, whichever shape the study's ``draw_and_fit`` returns."""

    rows: pd.DataFrame
    #: The samples, or the path of the file that holds them.
    samples: pd.DataFrame | Path | None = None
    truths: pd.DataFrame | None = None
    cached: bool = False
    paths: dict[str, Path] = field(default_factory=dict)
    #: The reference-result file ``_reference_rows`` actually read or wrote.  A study's
    #: ``reference_artifacts`` hook reads the same rows, and coupling the two by a literal
    #: file name broke the moment the driver renamed the file.
    reference_results: Path | None = None
    #: The reference's recorded failures, or ``None`` when it recorded none.
    reference_failures: pd.DataFrame | None = None
    #: The subject's recorded failures, or ``None`` when every fit succeeded.
    subject_failures: pd.DataFrame | None = None
    #: Whether a failed subject fit leaves its replicate without a reference input.
    reference_input_from_fit: bool = False
    #: A reference-only run's per-scenario comparator inputs; the comparator runs once each.
    scenario_inputs: dict[str, ScenarioInput] = field(default_factory=dict)
    #: Scenario -> the replicates it paired, for each scenario the 24-hour cap cut.
    capped: dict[str, int] = field(default_factory=dict)

    def recorded(self, record: StudyRecord) -> pd.DataFrame | None:
        """Both sides' records, the induced reference records included, or ``None``.

        A study whose reference input comes from the subject's fit loses the reference's
        replicate with the subject's, so each subject record induces a reference record.
        """
        frames = [self.subject_failures, self.reference_failures]
        if (
            self.subject_failures is not None
            and self.reference_input_from_fit
            and record.reference is not None
        ):
            frames.append(failures.induced(self.subject_failures, record=record))
        present = [frame for frame in frames if frame is not None and not frame.empty]
        if not present:
            return None
        return pd.concat(present, ignore_index=True).sort_values(
            ["implementation", "group_id"], ignore_index=True
        )


def _arguments(study: ModuleType, here: Path, reference: Reference | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Regenerate {study.STUDY.name} artefacts.")
    parser.add_argument("--replicates", type=int, default=study.PRIMARY_REPLICATES)
    parser.add_argument("--n", type=int, default=study.PRIMARY_N)
    parser.add_argument("--skip-properties", action="store_true")
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help="write disposable primary diagnostics without properties or a manifest",
    )
    parser.add_argument("--allow-failures", action="store_true")
    parser.add_argument("--output", type=Path, default=here)
    parser.add_argument("--jobs", type=int, default=available_cores())
    parser.add_argument(
        "--cache",
        type=Path,
        help="keep the run's scratch in this directory instead of the per-key default",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="discard this key's cached phases and checkpoints before the run",
    )
    # A declared run keeps its scratch and checkpoints until its PR merges, for audit.
    parser.add_argument("--keep-cache", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--refresh-python",
        action="store_true",
        help="refit the Python phase while retaining a compatible cached reference result",
    )
    if reference is None:
        parser.add_argument(
            "--reuse-subject",
            action="store_true",
            help=(
                "reuse the committed subject rows and records instead of refitting, for a "
                "study with no reference process to run (its comparator is pending or absent)"
            ),
        )
    if reference is not None or study.STUDY.comparator_state == "pending":
        parser.add_argument(
            "--reference-only",
            action="store_true",
            help=(
                "reuse the committed subject rows, re-draw the reference's declared replicate "
                "prefix from its seeds and run only the reference (X59)"
            ),
        )
        parser.add_argument(
            "--reference-prefix",
            type=int,
            help=(
                "with --reference-only: pair the first N replicates of every scenario instead "
                "of the declared prefix; a smoke run, refused into the committed directory"
            ),
        )
        parser.add_argument(
            "--subject",
            type=Path,
            help=(
                "with --reference-prefix: pair the subject rows of this directory's run instead "
                "of the committed ones, for a record that has committed none yet"
            ),
        )
        parser.add_argument(
            "--reference-deadline",
            type=_deadline,
            help=(
                "with --reference-only: an ISO 8601 time with its offset; each scenario pairs "
                "the longest prefix its committed timing predicts ends by then (the 24-hour cap)"
            ),
        )
    if reference is None and study.STUDY.comparator_state == "pending":
        parser.add_argument(
            "--reference-jobs",
            "--r-jobs",
            dest="reference_jobs",
            type=int,
            help="reference-process concurrency of a --reference-only run (defaults to --jobs)",
        )
    if reference is not None:
        parser.add_argument(
            "--skip-reference",
            "--skip-r",
            dest="skip_reference",
            action="store_true",
            help="reuse the committed reference rows",
        )
        parser.add_argument(
            "--reference-jobs",
            "--r-jobs",
            dest="reference_jobs",
            type=int,
            help="reference-process concurrency (defaults to --jobs)",
        )
    arguments = parser.parse_args()
    if arguments.replicates < 2 or arguments.n < 50:
        parser.error("replicates must be >= 2 and n must be >= 50")
    if arguments.replicates != study.PRIMARY_REPLICATES and not arguments.skip_properties:
        # A run whose count differs from the declared primary budget, in either direction,
        # is not a publishing run.  Each property module fixes its own budget, so the property
        # phase would run the declared study in full and show its verdicts before the
        # declaration is committed.  RM22's smoke run did exactly that.  Such a run writes
        # schema-bearing placeholders instead.
        print(
            f"--replicates {arguments.replicates} is not the declared "
            f"{study.PRIMARY_REPLICATES}, so the property study is skipped",
            flush=True,
        )
        arguments.skip_properties = True
    if getattr(arguments, "reference_jobs", None) is not None and arguments.reference_jobs < 1:
        parser.error("--reference-jobs must be >= 1")
    if getattr(arguments, "reference_prefix", None) is not None:
        if not arguments.reference_only:
            parser.error("--reference-prefix needs --reference-only")
        if arguments.reference_prefix < 2:
            parser.error("--reference-prefix must be >= 2")
    if getattr(arguments, "reference_deadline", None) is not None and (
        not arguments.reference_only or arguments.reference_prefix is not None
    ):
        # A smoke run measures its prefix whole; only a declared run is cut by the cap.
        parser.error("--reference-deadline needs --reference-only and no --reference-prefix")
    if getattr(arguments, "reference_deadline", None) is not None and arguments.cache is None:
        # The cap decisions live in the scratch, and a default scratch is deleted when the run
        # completes, so a later rerun would charge every scenario again.
        parser.error("--reference-deadline needs --cache, which keeps its cap decisions")
    if getattr(arguments, "subject", None) is not None and (
        getattr(arguments, "reference_prefix", None) is None
    ):
        # A declared run pairs the committed subject; another subject is a smoke's.
        parser.error("--subject needs --reference-only and --reference-prefix")
    if getattr(arguments, "reference_only", False):
        if getattr(arguments, "reuse_subject", False) or getattr(
            arguments, "skip_reference", False
        ):
            parser.error("--reference-only already reuses the subject and runs the reference")
        # The committed property files keep their bytes: the subject's evidence is not rerun.
        arguments.skip_properties = True
    return arguments


def _deadline(text: str) -> float:
    """``--reference-deadline``: an ISO 8601 time with its UTC offset, as epoch seconds."""
    import datetime

    try:
        moment = datetime.datetime.fromisoformat(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not an ISO 8601 time: {text!r}") from error
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError(f"{text!r} has no UTC offset")
    return moment.timestamp()


def _claim_scratch(scratch: Path, key: Mapping[str, Any], *, fresh: bool) -> None:
    """Record the resume key in ``scratch``, or refuse a scratch written under another key."""
    stamp = scratch / "_key.json"
    text = json.dumps(canonical(key), sort_keys=True, indent=1) + "\n"
    cached = [
        name for name in (*_PYTHON_CACHE, "reference-results.csv") if (scratch / name).exists()
    ] + [path.name for path in scratch.glob("reference-results__*.csv")]
    checkpointed = (scratch / CHECKPOINTS).exists()
    if fresh:
        for name in cached:
            (scratch / name).unlink()
        for pattern in ("*.calibration.json", "*.calibration.key", "*.csv.key"):
            for path in scratch.glob(pattern):
                path.unlink()
        shutil.rmtree(scratch / CHECKPOINTS, ignore_errors=True)
    elif (cached or checkpointed) and (
        not stamp.exists() or stamp.read_text(encoding="utf-8") != text
    ):
        raise RuntimeError(
            f"refused: {scratch} holds a run under another resume key; pass --fresh to "
            f"discard it, or choose another --cache"
        )
    stamp.write_text(text, encoding="utf-8", newline="\n")


def _python_phase(study: ModuleType, arguments: argparse.Namespace, scratch: Path) -> _Phase:
    """Draw the samples and fit the subject, reusing the scratch's phase when it holds one.

    :func:`main` keys the scratch by the resume key, so a phase found there was drawn under
    the same declaration, code and versions.  A phase that stopped part way leaves its
    replicate checkpoints, so the next run fits only the replicates it did not finish.
    ``--refresh-python`` discards both.
    """
    paths = {
        name: scratch / name for name in (*_PYTHON_CACHE, "reference-results.csv", _SUBJECT_PLUGINS)
    }
    stamp = paths["python-phase.json"]
    if arguments.refresh_python:
        stamp.unlink(missing_ok=True)
        shutil.rmtree(scratch / CHECKPOINTS, ignore_errors=True)
    if stamp.exists():
        written = json.loads(stamp.read_text(encoding="utf-8"))
        if all(paths[name].exists() for name in written["files"]):
            print(f"reusing the cached Python phase in {scratch}", flush=True)
            RUN_NOTES.append(f"resumed from {scratch}, reused the Python phase")
            failures_file = paths["python-failures.csv"]
            return _Phase(
                rows=pd.read_csv(paths["python-rows.csv.gz"], float_precision="round_trip"),
                cached=True,
                paths=paths,
                subject_failures=(
                    failures.read(failures_file)
                    if "python-failures.csv" in written["files"]
                    else None
                ),
                reference_input_from_fit=bool(written["reference_input_from_fit"]),
            )
        stamp.unlink()

    result = study.draw_and_fit(
        replicates=arguments.replicates, n=arguments.n, n_jobs=arguments.jobs
    )
    if not isinstance(result, replication.PhaseResult):
        raise TypeError(
            f"{study.STUDY.slug}: draw_and_fit returned {type(result).__name__}, not a PhaseResult"
        )
    archive = {"method": "gzip", "mtime": 0}
    files = ["python-rows.csv.gz"]
    write_csv(result.rows, paths["python-rows.csv.gz"], compression=archive)
    if result.samples is not None and result.truths is not None:
        if isinstance(result.samples, Path):
            # A study that spilled its samples hands over the assembled archive.
            shutil.move(result.samples, paths["samples.csv.gz"])
        else:
            write_csv(result.samples, paths["samples.csv.gz"], compression=archive)
        write_csv(result.truths, paths["truth.csv"])
        files += ["samples.csv.gz", "truth.csv"]
    paths["python-failures.csv"].unlink(missing_ok=True)
    paths[_SUBJECT_PLUGINS].unlink(missing_ok=True)
    if result.plugins is not None:
        write_csv(result.plugins, paths[_SUBJECT_PLUGINS])
        files.append(_SUBJECT_PLUGINS)
    if result.failures is not None:
        write_csv(result.failures, paths["python-failures.csv"])
        files.append("python-failures.csv")
    stamp.write_text(
        json.dumps(
            {"files": files, "reference_input_from_fit": result.reference_input_from_fit},
            indent=1,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return _Phase(
        rows=result.rows,
        samples=paths["samples.csv.gz"] if isinstance(result.samples, Path) else result.samples,
        truths=result.truths,
        paths=paths,
        subject_failures=result.failures,
        reference_input_from_fit=result.reference_input_from_fit,
    )


def _committed_subject(study: ModuleType, arguments: argparse.Namespace, here: Path) -> _Phase:
    """The committed subject rows and records, checked against the committed manifest.

    The subject-side analogue of ``--skip-reference``.  It serves a study that runs no
    reference process, for example to rerun the property families against committed Python
    rows while the comparator is pending.  The rows are read with round-trip float parsing, so
    rewriting them keeps their bytes.  A study whose reference reads samples built from the
    fit needs those samples, which are not committed, so the flag is offered only when no
    reference process runs.
    """
    record = study.STUDY
    manifest_path = here / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("--reuse-subject needs a committed manifest and committed rows")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    configured = manifest["configuration"]
    if (configured["replicates"], configured["n"]) != (arguments.replicates, arguments.n):
        raise RuntimeError(
            f"--reuse-subject: the committed rows are {configured['replicates']} x "
            f"n={configured['n']}, not {arguments.replicates} x n={arguments.n}"
        )
    if configured.get("scenario_n", {}) != dict(_declared_sizes(record, arguments.n)):
        raise RuntimeError(
            f"--reuse-subject: the committed rows have scenario sizes "
            f"{configured.get('scenario_n', {})}, not {_declared_sizes(record, arguments.n)}"
        )
    for name in ("replicates.parquet", failures.FAILURES):
        for path in row_parts(here / name):
            recorded = manifest["sha256"].get(path.name)
            if recorded is None:
                if path.exists() and name != failures.FAILURES:
                    raise RuntimeError(f"--reuse-subject: the manifest does not hash {path.name}")
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != recorded:
                raise RuntimeError(
                    f"--reuse-subject: {path.name} no longer matches its manifest hash"
                )
    committed = read_rows(here / "replicates.parquet")
    rows = committed.loc[committed["implementation"] == record.implementation].reset_index(
        drop=True
    )
    if rows.empty:
        raise RuntimeError(f"--reuse-subject: no committed {record.implementation} rows")
    recorded_failures = failures.read(here / failures.FAILURES)
    if recorded_failures is not None:
        recorded_failures = recorded_failures.loc[
            recorded_failures["implementation"] == record.implementation
        ].reset_index(drop=True)
        if recorded_failures.empty:
            recorded_failures = None
    print(f"reusing the committed {record.implementation} rows in {here}", flush=True)
    RUN_NOTES.append(f"reused the committed {record.implementation} rows")
    return _Phase(rows=rows, cached=True, subject_failures=recorded_failures)


# ---- the reference-only phase (X59) ----------------------------------------------------------

#: What a reference-only phase writes in its scratch, and the stamp that names a finished one.
_REFERENCE_INPUTS = "reference-inputs.json"
#: ``cleverly``'s untargeted plug-in per paired replicate, for the parity inputs.
_SUBJECT_PLUGINS = "subject-plugins.csv"
#: The parity artefacts of a study that declares ``PARITY``.
PARITY_ARTIFACTS = ("parity.csv", "parity-replicates.csv")


def compared_record(study: ModuleType, arguments: argparse.Namespace, here: Path) -> StudyRecord:
    """The record a ``--reference-only`` run pairs under.

    A pending record is promoted for the run: its pending comparator becomes the reference, and
    the study module's ``COMPARATOR_DECLARATION`` adds the fields the comparator run declares
    (the prefix, the unpaired cells, the paired role).  The registration commit makes those
    fields the record's own once the runs land.  ``--reference-prefix N`` replaces the prefix
    with the first ``N`` replicates of every paired scenario, for a smoke run, and is refused
    into the committed directory.
    """
    record = study.STUDY
    declaration = dict(getattr(study, "COMPARATOR_DECLARATION", {}) or {})
    if record.comparator_state == "pending":
        record = dataclasses.replace(
            record,
            reference=record.pending_reference,
            pending_reference=None,
            pending_reason="",
            **declaration,
        )
    elif declaration:
        raise RuntimeError(
            f"{record.slug} is compared already; its COMPARATOR_DECLARATION belongs in the record"
        )
    prefix = getattr(arguments, "reference_prefix", None)
    if prefix is not None:
        if Path(arguments.output).resolve() == here.resolve():
            raise RuntimeError(
                "--reference-prefix is a smoke run; pass an --output outside the committed "
                "directory"
            )
        paired = record.reported(str(record.reference))
        record = dataclasses.replace(
            record,
            reference_replicates={name: min(prefix, record.replicates) for name in paired},
        )
    return record


def check_comparator_declaration(
    study: ModuleType, record: StudyRecord, arguments: argparse.Namespace
) -> None:
    """Refuse a declared reference-only run whose prefix or parity tolerance is undeclared.

    Both refusals come before any input is drawn.  A paired scenario without a declared
    ``reference_replicates`` entry would pair every replicate, which no sizing rule chose.  A
    parity gate without its tolerance would fail only after the comparator ran.  A smoke run
    (``--reference-prefix``) declares its own prefix and reads its gates at the floor.
    """
    if getattr(arguments, "reference_prefix", None) is not None:
        return
    paired = record.reported(str(record.reference))
    missing = sorted(set(paired) - set(record.reference_replicates))
    if missing:
        raise RuntimeError(
            f"{record.slug} declares no reference_replicates for {missing}: the declared run "
            "pairs a declared prefix, so add it to COMPARATOR_DECLARATION (or pass "
            "--reference-prefix for a smoke run)"
        )
    declaration = getattr(study, "PARITY", None)
    if declaration is not None:
        declaration.check_declared()
    if getattr(arguments, "reference_deadline", None) is not None:
        # The cap charges the committed timings; refuse moved ones before any input is drawn.
        reference_costs(study)


def _paired_keys(record: StudyRecord, n: int) -> list[tuple[str, int, int]]:
    """``(scenario, replicate, n)`` of every paired replicate, replicate-major (M6)."""
    reference = str(record.reference)
    sizes = record.sizes(n)
    counts = {name: record.replicates_of(reference, name) for name in record.reported(reference)}
    return [
        (name, replicate, sizes[name])
        for replicate in range(max(counts.values(), default=0))
        for name in record.scenarios
        if name in counts and replicate < counts[name]
    ]


def _archive_columns(module: ModuleType, scenario: str, n: int) -> list[str]:
    """One scenario archive's columns: the keys, then what the scenario's hook writes.

    Read off replicate 0 at the scenario's own size, which the archive pairs first.  A smaller
    probe is a different sample: its plug-in can leave the Q bound that every paired replicate
    keeps (X59 smoke row 50: ``binary_k3`` at n = 200).
    """
    sample = module.reference_sample(scenario, n, 0)
    keys = ["scenario", "replicate", "row"]
    return keys + [column for column in sample.frame.columns if column not in keys]


def _reference_input(
    module_name: str,
    columns: Mapping[str, list[str]],
    reported: dict[str, tuple[str, ...]],
    key: tuple[str, int, int],
) -> tuple[str, bytes, int, list[dict[str, Any]], list[dict[str, Any]]]:
    """One paired replicate of one scenario: its gzip CSV member, line count, truths, plug-ins."""
    import importlib
    import io

    scenario, replicate, n = key
    module = importlib.import_module(module_name)
    sample = module.reference_sample(scenario, n, replicate)
    frame = sample.frame.copy()
    unknown = sorted(set(frame.columns) - set(columns[scenario]))
    if unknown:
        raise RuntimeError(f"{scenario} replicate {replicate} wrote undeclared columns {unknown}")
    frame.insert(0, "row", range(len(frame)))
    frame.insert(0, "replicate", replicate)
    frame.insert(0, "scenario", scenario)
    text = io.StringIO()
    frame.reindex(columns=columns[scenario]).to_csv(
        text, index=False, header=False, lineterminator="\n"
    )
    member = gzip.compress(text.getvalue().encode("utf-8"), mtime=0)
    wanted = reported[scenario]
    truths = [
        {
            "scenario": scenario,
            "replicate": replicate,
            "estimand": name,
            "truth": sample.truths[name],
        }
        for name in wanted
    ]
    plugins = [
        {"scenario": scenario, "replicate": replicate, "estimand": name, "subject_plugin": value}
        for name, value in sample.plugins.items()
        if name in wanted
    ]
    return scenario, member, len(frame), truths, plugins


def _ordered_map(function: Any, keys: list[Any], jobs: int) -> Iterator[Any]:
    """``function`` over ``keys`` in order, at most ``2 jobs`` results in flight."""
    if jobs <= 1:
        yield from map(function, keys)
        return
    import concurrent.futures
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(jobs, mp_context=context) as pool:
        pending: list[Any] = []
        queued = iter(keys)
        for key in queued:
            pending.append(pool.submit(function, key))
            if len(pending) >= 2 * jobs:
                break
        while pending:
            done = pending.pop(0)
            yield done.result()
            for key in queued:
                pending.append(pool.submit(function, key))
                break


@dataclass(frozen=True)
class ScenarioInput:
    """One paired scenario's comparator inputs.

    Parameters
    ----------
    samples : Path
        The scenario's archive: one gzip member per paired replicate, in replicate order.
    truth : Path
        The scenario's truth rows.
    lines : int
        The most archive lines one replicate holds, which sizes the runner's read chunk.
    offsets : tuple of int
        The archive's byte length after its header and after each replicate's member, so the
        first ``m`` replicates are its first ``offsets[m]`` bytes (:func:`capped_inputs`).
    """

    samples: Path
    truth: Path
    lines: int
    offsets: tuple[int, ...] = ()


@dataclass(frozen=True)
class ReferenceInputs:
    """What :func:`write_reference_inputs` writes.

    Parameters
    ----------
    paths : dict[str, Path]
        ``truth.csv`` (every scenario's truth rows) and the subject's plug-ins.
    scenarios : dict[str, ScenarioInput]
        Each paired scenario's own archive and truth, in record order.
    """

    paths: dict[str, Path]
    scenarios: dict[str, ScenarioInput]


def scenario_input_paths(scratch: Path, scenario: str) -> tuple[Path, Path]:
    """Where one scenario's archive and truth rows live in ``scratch``."""
    return scratch / f"samples__{scenario}.csv.gz", scratch / f"truth__{scenario}.csv"


def write_reference_inputs(
    study: ModuleType, record: StudyRecord, n: int, scratch: Path, *, jobs: int
) -> ReferenceInputs:
    """Re-draw the paired prefix from its seeds and write the comparator's inputs (M6).

    No ``cleverly`` fit runs.  Each paired ``(scenario, replicate)`` is drawn by the study's own
    ``reference_sample`` hook, which builds every column the runner reads from the law and the
    plan.  Each scenario gets its own archive of concatenated gzip members in replicate order,
    so ``study_stream`` reads one replicate of one scenario as one group, and its own truth
    file.  The comparator runs once per scenario (:func:`_reference_rows`).
    """
    import functools

    keys = _paired_keys(record, n)
    if not keys:
        raise RuntimeError(f"{record.slug}: the reference pairs no replicate")
    reported = {
        name: tuple(cells) for name, cells in record.reported(str(record.reference)).items()
    }
    names = [name for name in record.scenarios if name in reported]
    sizes = record.sizes(n)
    columns = {name: _archive_columns(study, name, sizes[name]) for name in names}
    worker = functools.partial(_reference_input, study.__name__, columns, reported)
    truths: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    plugins: list[dict[str, Any]] = []
    lines = dict.fromkeys(names, 0)
    offsets: dict[str, list[int]] = {name: [] for name in names}
    archives = {name: scenario_input_paths(scratch, name) for name in names}
    partials = {
        name: archives[name][0].with_name(archives[name][0].name + ".partial") for name in names
    }
    streams = {name: partials[name].open("wb") for name in names}
    try:
        for name in names:
            header = gzip.compress((",".join(columns[name]) + "\n").encode("utf-8"), mtime=0)
            streams[name].write(header)
            offsets[name].append(len(header))
        for done, (name, member, count, truth_rows, plugin_rows) in enumerate(
            _ordered_map(worker, keys, jobs), start=1
        ):
            streams[name].write(member)
            offsets[name].append(offsets[name][-1] + len(member))
            lines[name] = max(lines[name], count)
            truths[name] += truth_rows
            plugins += plugin_rows
            if done % 50 == 0 or done == len(keys):
                print(f"wrote {done}/{len(keys)} paired samples", flush=True)
    finally:
        for stream in streams.values():
            stream.close()
    truth_columns = ["scenario", "replicate", "estimand", "truth"]
    for name in names:
        partials[name].replace(archives[name][0])
        write_csv(pd.DataFrame(truths[name], columns=truth_columns), archives[name][1])
    paths = {"truth.csv": scratch / "truth.csv", _SUBJECT_PLUGINS: scratch / _SUBJECT_PLUGINS}
    write_csv(
        pd.DataFrame([row for name in names for row in truths[name]], columns=truth_columns),
        paths["truth.csv"],
    )
    write_csv(
        pd.DataFrame(plugins, columns=["scenario", "replicate", "estimand", "subject_plugin"]),
        paths[_SUBJECT_PLUGINS],
    )
    scenarios = {
        name: ScenarioInput(
            samples=archives[name][0],
            truth=archives[name][1],
            lines=lines[name],
            offsets=tuple(offsets[name]),
        )
        for name in names
    }
    return ReferenceInputs(paths=paths, scenarios=scenarios)


def capped_inputs(
    inputs: ScenarioInput, replicates: int, scratch: Path, name: str
) -> ScenarioInput:
    """The first ``replicates`` replicates of one scenario's inputs, for the 24-hour cap.

    The archive holds one gzip member per replicate in replicate order, so the prefix is a
    byte prefix of it (:attr:`ScenarioInput.offsets`); the truth rows are filtered to match.
    """
    if not 1 <= replicates < len(inputs.offsets) - 1:
        raise ValueError(
            f"{name}: a cut keeps 1 to {len(inputs.offsets) - 2} of its "
            f"{len(inputs.offsets) - 1} replicates, not {replicates}"
        )
    samples = scratch / f"samples__{name}__cap{replicates}.csv.gz"
    truth = scratch / f"truth__{name}__cap{replicates}.csv"
    with inputs.samples.open("rb") as source, samples.open("wb") as target:
        target.write(source.read(inputs.offsets[replicates]))
    rows = pd.read_csv(inputs.truth, float_precision="round_trip")
    write_csv(rows.loc[rows["replicate"] < replicates], truth)
    return ScenarioInput(
        samples=samples,
        truth=truth,
        lines=inputs.lines,
        offsets=inputs.offsets[: replicates + 1],
    )


def _reference_only_phase(
    study: ModuleType,
    record: StudyRecord,
    arguments: argparse.Namespace,
    here: Path,
    scratch: Path,
) -> _Phase:
    """The committed subject, and the comparator inputs of the paired prefix (X59 section 3).

    The subject rows and records are the committed ones, checked against the committed manifest
    as ``--reuse-subject`` checks them.  The inputs are re-drawn from the seeds, reused from the
    scratch when a finished phase of the same paired keys and reference environment is there.
    """
    phase = _committed_subject(study, arguments, _subject_directory(arguments, here))
    phase.paths = {
        name: scratch / name for name in ("truth.csv", "reference-results.csv", _SUBJECT_PLUGINS)
    }
    _attach_reference_inputs(study, record, arguments, scratch, phase)
    return phase


def _attach_reference_inputs(
    study: ModuleType,
    record: StudyRecord,
    arguments: argparse.Namespace,
    scratch: Path,
    phase: _Phase,
) -> None:
    """Set ``phase.scenario_inputs``: the paired prefix re-drawn per scenario (M6).

    Reused from the scratch when a finished write of the same paired keys and reference
    environment is there; otherwise :func:`write_reference_inputs` draws them and the stamp
    records what it wrote.
    """
    stamp = scratch / _REFERENCE_INPUTS
    keys = [list(key) for key in _paired_keys(record, arguments.n)]
    environment = reference_environment(study)
    if stamp.exists():
        written = json.loads(stamp.read_text(encoding="utf-8"))
        lines = written.get("lines", {})
        held_offsets = written.get("offsets", {})
        scenarios = {
            name: ScenarioInput(
                *scenario_input_paths(scratch, name),
                lines=int(count),
                offsets=tuple(int(value) for value in held_offsets.get(name, ())),
            )
            for name, count in lines.items()
        }
        held = [phase.paths["truth.csv"], phase.paths[_SUBJECT_PLUGINS]] + [
            path for inputs in scenarios.values() for path in (inputs.samples, inputs.truth)
        ]
        if (
            written.get("keys") == keys
            and written.get("environment") == environment
            and scenarios
            and all(inputs.offsets for inputs in scenarios.values())
            and all(path.exists() for path in held)
        ):
            print(f"reusing the reference inputs in {scratch}", flush=True)
            RUN_NOTES.append(f"resumed from {scratch}, reused the reference inputs")
            phase.scenario_inputs = scenarios
            return
        stamp.unlink()
    inputs = write_reference_inputs(study, record, arguments.n, scratch, jobs=arguments.jobs)
    stamp.write_text(
        json.dumps(
            {
                "environment": environment,
                "keys": keys,
                "lines": {name: value.lines for name, value in inputs.scenarios.items()},
                "offsets": {name: list(value.offsets) for name, value in inputs.scenarios.items()},
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    phase.scenario_inputs = dict(inputs.scenarios)


def _full_run_reference_inputs(
    study: ModuleType,
    record: StudyRecord,
    arguments: argparse.Namespace,
    scratch: Path,
    phase: _Phase,
) -> None:
    """Give a full run's reference the per-scenario inputs a reference-only run would draw.

    A study with a ``reference_sample`` hook whose ``draw_and_fit`` hands over no samples
    pairs its comparator on inputs re-drawn by that hook, as the reference-only run does.
    Without them the single-sample path looked for a ``samples.csv.gz`` the Python phase never
    wrote (X151 regen, local ``two_phase_tmle``).  A study whose fit does hand over samples
    keeps its single-sample reference unchanged.
    """
    if not hasattr(study, "reference_sample") or phase.paths["samples.csv.gz"].exists():
        return
    if phase.paths[_SUBJECT_PLUGINS].exists():
        raise RuntimeError(
            f"{record.slug}: the Python phase wrote subject plug-ins but no samples; the "
            "re-drawn reference inputs would overwrite those plug-ins"
        )
    _attach_reference_inputs(study, record, arguments, scratch, phase)


def parity_inputs(phase: _Phase) -> pd.DataFrame:
    """``parity-replicates.csv``: the subject's plug-ins beside the reference's ``gcomp`` values.

    The reference writes its untargeted estimate in an extra ``gcomp_estimate`` column of its
    rows where it computes one; the shared replicate schema drops that column, so it travels
    here.
    """
    plugins_path = phase.paths.get(_SUBJECT_PLUGINS)
    plugins = (
        pd.read_csv(plugins_path, float_precision="round_trip")
        if plugins_path is not None and plugins_path.exists()
        else pd.DataFrame(columns=["scenario", "replicate", "estimand", "subject_plugin"])
    )
    results = phase.reference_results
    gcomp = pd.DataFrame(columns=["scenario", "replicate", "estimand", "reference_gcomp"])
    if results is not None and results.exists():
        held = pd.read_csv(results, float_precision="round_trip")
        if "gcomp_estimate" in held.columns:
            gcomp = held.loc[:, ["scenario", "replicate", "estimand", "gcomp_estimate"]].rename(
                columns={"gcomp_estimate": "reference_gcomp"}
            )
    merged = plugins.merge(gcomp, on=["scenario", "replicate", "estimand"], how="outer")
    return merged.loc[:, list(parity.INPUT_COLUMNS)].sort_values(
        ["scenario", "replicate", "estimand"], ignore_index=True
    )


def _reference_key(
    reference: Reference, here: Path, samples: Path | None, truths: Path | None
) -> str | None:
    """What a cached reference result must have been written under, or ``None``.

    The key is the reference run's resume key and its image content: equal sources, inputs,
    declaration, environment, code and versions.  Outside :func:`main` there is no key.
    """
    active = _ACTIVE.get()
    if active is None or samples is None or truths is None or not samples.exists():
        return None
    fields = leaf_key(reference, active.key, here, samples, truths)
    return f"{digest(fields)[:12]}\n{image_content(reference.image)}\n"


def _reference_rows(
    study: ModuleType,
    reference: Reference,
    arguments: argparse.Namespace,
    here: Path,
    phase: _Phase,
    record: StudyRecord | None = None,
) -> pd.DataFrame:
    record = study.STUDY if record is None else record
    # ``--skip-reference`` is only registered when the study declares a reference, so the one
    # ``getattr`` here stands in for a flag an unpaired study never carries.
    if getattr(arguments, "skip_reference", False):
        committed = read_rows(here / "replicates.parquet")
        sizes = record.sizes(arguments.n)
        rows = committed.loc[
            (committed["implementation"] == record.reference)
            & (committed["replicate"] < arguments.replicates)
            & (committed["n"] == committed["scenario"].map(sizes).fillna(arguments.n))
        ]
        if rows.empty:
            raise RuntimeError("no compatible committed reference rows for --skip-reference")
        committed_failures = failures.read(here / failures.FAILURES)
        induced = (
            committed_failures is not None
            and (committed_failures["class"] == failures.PAIRED_INPUT_MISSING).any()
        )
        if phase.reference_input_from_fit and (induced or phase.subject_failures is not None):
            # The committed reference rows were fitted on samples built from the committed
            # subject fits, and the subject's failed fits decide which samples exist.
            raise RuntimeError(
                "--skip-reference cannot pair the committed reference rows with this run: the "
                "reference input comes from the subject's fit, and a subject fit failed"
            )
        if committed_failures is not None:
            committed_failures = committed_failures.loc[
                committed_failures["implementation"] == record.reference
            ]
            phase.reference_failures = _failures_below(committed_failures, arguments.replicates)
        return rows
    if phase.scenario_inputs:
        return _reference_rows_by_scenario(study, reference, arguments, here, phase, record)
    cached_reference = phase.paths["reference-results.csv"]
    phase.reference_results = cached_reference
    stamp = cached_reference.with_name(f"{cached_reference.name}.key")
    expected = _reference_key(
        reference, here, phase.paths.get("samples.csv.gz"), phase.paths.get("truth.csv")
    )
    if (
        expected is not None
        and cached_reference.exists()
        and stamp.exists()
        and stamp.read_text(encoding="utf-8") == expected
    ):
        print(f"reusing the cached reference phase in {cached_reference.parent}", flush=True)
        RUN_NOTES.append(f"resumed from {cached_reference.parent}, reused the reference phase")
        phase.reference_failures = _reference_failures(str(record.reference), cached_reference)
        return pd.read_csv(cached_reference)
    stamp.unlink(missing_ok=True)
    environment = reference_environment(study)
    reference.run(
        here,
        phase.paths["samples.csv.gz"],
        phase.paths["truth.csv"],
        cached_reference,
        cores=(getattr(arguments, "reference_jobs", None) or arguments.jobs),
        # Only a study that declares REFERENCE_ENVIRONMENT forwards one.
        **({"env": environment} if environment else {}),  # type: ignore[arg-type]
    )
    if expected is not None and reference.interpreter != "Rscript":
        # An R run writes its own stamp when it completes; any other reference gets it here.
        stamp.write_text(expected, encoding="utf-8", newline="\n")
    phase.reference_failures = _reference_failures(str(record.reference), cached_reference)
    return pd.read_csv(cached_reference)


#: The runner reads its archive in chunks of this many lines (``study_stream``'s ``chunk_lines``).
CHUNK_LINES_ENV = "CLEVERLY_R_CHUNK_LINES"
#: The archive lines of one replicate, which a streamed run's calibration sizes its chunk by.
REPLICATE_LINES_ENV = "CLEVERLY_R_REPLICATE_LINES"


def chunk_lines(lines: int, cores: int) -> int:
    """A read chunk of ``cores`` replicates of ``lines`` archive lines each.

    ``study_stream`` carries a chunk's last replicate into the next read and fits the rest, so
    after the first read every read fits ``cores`` replicates: one round on ``cores`` workers,
    and one round on any worker count that divides it.  A calibrated run replaces it with
    :func:`stream_plan`'s chunk.
    """
    return max(cores, 1) * max(lines, 1)


def _concatenate_csv(sources: Sequence[Path], target: Path) -> None:
    """``sources`` as one CSV of their bytes, under the first header; refuses another header."""
    header: str | None = None
    with target.open("w", encoding="utf-8", newline="\n") as out:
        for source in sources:
            with source.open(encoding="utf-8", newline="") as stream:
                first = stream.readline()
                if header is None:
                    header = first
                    out.write(first)
                elif first != header:
                    raise RuntimeError(f"{source.name} has another header than {sources[0].name}")
                body = stream.read()
            out.write(body if not body or body.endswith("\n") else body + "\n")


#: The committed sizing inputs: the smoke's timings and memory plans, and the declaration.
SIZING = ROOT / "tests" / "canonical" / "x59_sizing"


def reference_costs(study: ModuleType) -> tuple[dict[str, parity.ScenarioCost], float]:
    """``study``'s paired scenarios at the sizing rule's cost model, and its contention.

    The cap charges a scenario as the sizing rule did: the committed smoke timings and memory
    plans (``tests/canonical/x59_sizing``) at the declared contention.
    """
    from tests.canonical import x59_smoke

    labels = [label for label, held in x59_smoke.STUDIES.items() if held[0] == study.__name__]
    if not labels:
        raise RuntimeError(f"{study.__name__} has no committed sizing inputs for the cap")
    declared = json.loads((SIZING / "sizing.json").read_text(encoding="utf-8"))
    held = sizing_digests()
    if held != declared["sha256"]:
        moved = sorted(
            name
            for name in set(held) | set(declared["sha256"])
            if held.get(name) != declared["sha256"].get(name)
        )
        raise RuntimeError(
            f"the committed sizing inputs differ from sizing.json's digests: {moved}; the cap "
            "charges only the declared timings"
        )
    costs = x59_smoke.sizing_costs(SIZING / "timing", SIZING / "memory")
    prefix = f"{labels[0]}:"
    own = {key[len(prefix) :]: cost for key, cost in costs.items() if key.startswith(prefix)}
    return own, float(declared["contention"])


def sizing_digests() -> dict[str, str]:
    """The sha256 of each committed sizing CSV, on LF line endings whatever the checkout."""
    return {
        str(path.relative_to(SIZING).as_posix()): hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for path in sorted(SIZING.glob("*/*.csv"))
    }


#: The file in a run's scratch that holds each scenario's cap decision, made once.
CAP_DECISIONS = "cap.json"


def _cap_decisions(path: Path, deadline: float | None) -> dict[str, int | str]:
    """The cap decisions a resumed run already made, under the same deadline.

    A decision is made once, before its scenario starts, and a resume reads it back instead
    of charging the scenario again: a re-charge would re-cut a cut scenario, cut an
    interrupted whole one, and publish a finished one as unpaired past the deadline.
    """
    if not path.exists():
        return {}
    held = json.loads(path.read_text(encoding="utf-8"))
    if deadline is None or float(held["deadline"]) != deadline:
        raise RuntimeError(
            f"{path} holds the cap decisions of --reference-deadline {held['deadline_iso']}; "
            "resume with that deadline"
        )
    return dict(held["decisions"])


def _write_cap_decisions(path: Path, deadline: float, decisions: Mapping[str, int | str]) -> None:
    import datetime

    payload = {
        "deadline": deadline,
        "deadline_iso": datetime.datetime.fromtimestamp(deadline, datetime.UTC).isoformat(),
        "decisions": dict(decisions),
    }
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    partial.replace(path)


def _now() -> float:
    """The wall clock the cap reads, in seconds since the epoch."""
    return time.time()


def reference_order(study: ModuleType, names: Sequence[str]) -> list[str]:
    """The order the comparator runs ``names`` in: the study's ``REFERENCE_LAST`` at the end.

    Under the 24-hour cap the cut falls on what runs last, so the costliest scenario is
    placed there and the cheap ones pair their whole prefix first.
    """
    last = tuple(getattr(study, "REFERENCE_LAST", ()))
    unknown = sorted(set(last) - set(names))
    if unknown:
        raise RuntimeError(f"REFERENCE_LAST names {unknown}, which the reference does not pair")
    return [name for name in names if name not in last] + list(last)


def _reference_rows_by_scenario(
    study: ModuleType,
    reference: Reference,
    arguments: argparse.Namespace,
    here: Path,
    phase: _Phase,
    record: StudyRecord,
) -> pd.DataFrame:
    """A reference-only run: the comparator once per paired scenario, its rows concatenated.

    One replicate of one scenario is one ``study_stream`` group, and a read holds as many as
    the calibration says keep the most workers busy (:func:`stream_plan`), so the scenario's
    replicates fit in parallel.  Each scenario's run is resumable and cached on its own key.

    With ``--reference-deadline``, each scenario is charged once, before it first starts
    (:func:`tests.studies.evidence.parity.capped_prefix`), and pairs the longest prefix
    predicted to end by the deadline; a scenario with no such prefix of 2 is not run.  The
    decision is written to the scratch's :data:`CAP_DECISIONS` with the deadline before the
    scenario starts, and a resume reads it back (:func:`_cap_decisions`), so an interruption
    moves no decision.  Each cut is recorded in ``phase.capped``.  A running scenario is never
    stopped: the 3-hour reserve of the 24-hour cap absorbs a scenario that runs past its
    prediction.
    """
    cores = getattr(arguments, "reference_jobs", None) or arguments.jobs
    environment = reference_environment(study)
    combined = phase.paths["reference-results.csv"]
    deadline = getattr(arguments, "reference_deadline", None)
    costs, contention = reference_costs(study) if deadline is not None else ({}, 1.0)
    decisions_path = combined.parent / CAP_DECISIONS
    decisions = _cap_decisions(decisions_path, deadline)
    outputs: list[Path] = []
    for name in reference_order(study, list(phase.scenario_inputs)):
        inputs = phase.scenario_inputs[name]
        output = combined.with_name(f"reference-results__{name}.csv")
        if deadline is not None:
            declared = record.replicates_of(str(record.reference), name)
            if name not in decisions:
                if name not in costs:
                    raise RuntimeError(f"{name} has no committed timing for the cap to charge")
                charged = parity.capped_prefix(
                    costs[name], declared, deadline - _now(), contention=contention
                )
                decisions[name] = "whole" if charged >= declared else charged
                _write_cap_decisions(decisions_path, deadline, decisions)
            decision = decisions[name]
            if decision != "whole":
                kept = int(decision)
                phase.capped[name] = kept
                print(f"the cap pairs {kept} of {declared} replicates of {name}", flush=True)
                RUN_NOTES.append(f"the 24-hour cap paired {kept} of {declared} of {name}")
                if kept == 0:
                    continue
                inputs = capped_inputs(inputs, kept, combined.parent, name)
                output = combined.with_name(f"reference-results__{name}__cap{kept}.csv")
        stamp = output.with_name(f"{output.name}.key")
        expected = _reference_key(reference, here, inputs.samples, inputs.truth)
        cached = (
            expected is not None
            and output.exists()
            and stamp.exists()
            and stamp.read_text(encoding="utf-8") == expected
        )
        outputs.append(output)
        if cached:
            print(f"reusing the cached reference rows of {name}", flush=True)
            RUN_NOTES.append(f"resumed from {output.parent}, reused the reference rows of {name}")
            continue
        stamp.unlink(missing_ok=True)
        print(f"reference run of {name}", flush=True)
        reference.run(
            here,
            inputs.samples,
            inputs.truth,
            output,
            cores=cores,
            env={
                **environment,
                CHUNK_LINES_ENV: str(chunk_lines(inputs.lines, cores)),
                REPLICATE_LINES_ENV: str(inputs.lines),
            },
        )
        if expected is not None and reference.interpreter != "Rscript":
            stamp.write_text(expected, encoding="utf-8", newline="\n")
    if not outputs:
        raise RuntimeError(f"{record.slug}: the cap left no paired scenario to run")
    _concatenate_csv(outputs, combined)
    failed = [failures_path(output) for output in outputs if failures_path(output).exists()]
    failures_path(combined).unlink(missing_ok=True)
    if failed:
        _concatenate_csv(failed, failures_path(combined))
    phase.reference_results = combined
    phase.reference_failures = _reference_failures(str(record.reference), combined)
    return pd.read_csv(combined)


def cap_record(
    declared: Mapping[str, int],
    capped: Mapping[str, int],
    table: pd.DataFrame | None,
    deadline: float,
) -> dict[str, Any]:
    """The manifest's account of the cap: each cut, and one limit line per cut scenario.

    A limit line names what the cut scenario still claims: its exact cells graded at the kept
    prefix, or reported without a verdict under :data:`~tests.studies.evidence.parity.EXACT_FLOOR`.
    """
    import datetime

    ungraded = set() if table is None else set(parity.ungraded_cells(table)["scenario"])
    limits = []
    for name, kept in capped.items():
        if kept == 0:
            reading = "not paired: no prefix of 2 fit before the deadline"
        elif name in ungraded:
            reading = (
                f"its exact cells report without a verdict, under the floor of "
                f"{parity.EXACT_FLOOR} paired replicates"
            )
        else:
            reading = "its exact cells are graded at the kept prefix"
        limits.append(f"{name}: the 24-hour cap paired {kept} of {declared[name]}; {reading}")
    return {
        "deadline": datetime.datetime.fromtimestamp(deadline, datetime.UTC).isoformat(),
        "paired": {name: {"declared": declared[name], "kept": capped[name]} for name in capped},
        "limits": limits,
    }


def capped_record(record: StudyRecord, capped: Mapping[str, int]) -> StudyRecord:
    """``record`` pairing only what the cap left: each cut scenario at its kept prefix.

    A scenario the cap left with no replicate leaves the paired cells, so no reader looks for
    its reference rows.
    """
    if not capped:
        return record
    reference = str(record.reference)
    reported = {
        name: cells
        for name, cells in record.reported(reference).items()
        if capped.get(name, 2) >= 2
    }
    counts = {
        name: int(capped.get(name, record.replicates_of(reference, name))) for name in reported
    }
    return dataclasses.replace(record, reference_scenarios=reported, reference_replicates=counts)


def _failures_below(frame: pd.DataFrame, replicates: int) -> pd.DataFrame | None:
    """The records of replicates below ``replicates``; each record holds one replicate."""
    single = frame["replicates"].astype(str).str.fullmatch(r"\d+")
    if not single.all():
        raise RuntimeError("a failure record holds more than one replicate")
    kept = frame.loc[frame["replicates"].astype(int) < replicates]
    return None if kept.empty else kept.reset_index(drop=True)


def _reference_failures(reference_name: str, results: Path) -> pd.DataFrame | None:
    """The harness's failure records beside ``results``, labelled with the reference's name.

    The harness does not know the implementation's name; the rows carry it, and every record
    of this file is the reference's.
    """
    path = failures_path(results)
    if not path.exists():
        return None
    raw = pd.read_csv(path, dtype={"scenarios": str, "replicates": str}, keep_default_na=False)
    if raw.empty:
        return None
    raw.insert(0, "implementation", reference_name)
    frame = raw.loc[:, list(failures.FAILURE_COLUMNS)]
    for message, count in frame["message"].value_counts().items():
        print(f"recorded failure ({count}x): {message}", flush=True)
    return frame.sort_values(["implementation", "group_id"], ignore_index=True)


def _property_artifacts(
    properties: ModuleType,
    arguments: argparse.Namespace,
    here: Path,
    paths: dict[str, Path],
    record: StudyRecord,
) -> tuple[pd.DataFrame | None, tuple[str, ...]]:
    """The property study, or the committed rows, or a schema-bearing placeholder.

    Returns the summary when it was computed, and ``None`` when the artefacts were reused or
    stubbed -- so the failure gate below can tell "every cell passed" from "no cell ran".

    A record that declares ``property_artifacts`` gets its rows and those files from the
    property module's ``generate_property_artifacts`` hook, from the same fits.

    The second item names the property failure files written beside the rows, which the
    manifest hashes: all three when a property fit recorded a failure, none otherwise.

    A recorded property failure costs its cells one replicate each.  The rows are stamped
    and reconciled with the records, the summary is the complete-case one, and the
    accounting turns red the rows that lost more than ``FAILURE_BOUND`` allows or that a
    worst case breaks (:func:`tests.studies.evidence.property_failures.property_accounting`).
    """
    out = paths["properties.csv"].parent
    if record.record_kind == "moments":
        # A moments record is computed by its module's sharded run and combine (plan 5.7); the
        # driver reuses the committed record and hashes it.
        names = ("properties.csv", *MOMENT_RECORD_FILES)
        if not all(row_file_exists(here / name) for name in names):
            raise RuntimeError(f"{record.slug}: no committed moment record in {here}")
        committed = tuple(name for name in PROPERTY_FAILURE_FILES if row_file_exists(here / name))
        for name in (*names, *committed):
            if (out / name).resolve() != (here / name).resolve():
                remove_row_file(out / name)
                for part in row_parts(here / name):
                    shutil.copyfile(part, out / part.name)
        return None, committed
    if not arguments.skip_properties:
        extras: dict[str, pd.DataFrame] = {}
        with replication.recording(
            record.implementation, witness=properties.PROPERTY_WITNESS
        ) as recorded:
            if record.property_artifacts:
                rows, extras = properties.generate_property_artifacts(n_jobs=arguments.jobs)
            else:
                rows = properties.generate_property_rows(n_jobs=arguments.jobs)
        if set(extras) != set(record.property_artifacts):
            raise RuntimeError(
                f"{record.slug} produced property artifacts {sorted(extras)}, "
                f"expected {sorted(record.property_artifacts)}"
            )
        for name, frame in extras.items():
            write_csv(frame, paths[name])
        records = property_failures.frame(recorded)
        witnesses = recorded.witness_values
        rows = property_failures.stamp(rows, records)
        # A family with a cell left below two survivors is not summarized: the cell exceeds
        # every bound, so its family reads ``bound exceeded`` instead of stopping the phase.
        exhausted = property_failures.exhausted(rows, records)
        kept, kept_records, aside, aside_accounting = property_failures.set_aside(
            rows,
            records,
            {family for family, _ in exhausted},
            bound=float(properties.FAILURE_BOUND),
        )
        property_failures.reconcile(
            kept, kept_records, derived=getattr(properties, "DERIVED_CELLS", None)
        )
        # The rows' CSV text goes to disk here, and becomes the Parquet file once the summary
        # and the accounting are done with the rows: a study of tens of millions of rows
        # cannot hold the frame and the table it writes at once.
        spooled = spool_rows(rows, _spool_directory(out))
        try:
            if kept.empty:
                # A study with no property cell takes its module's empty summary, which
                # carries the verdict columns the gate reads; the set-aside frame has none.
                summary = (
                    properties.summarize_properties(kept)
                    if aside.empty
                    else pd.DataFrame(columns=aside.columns)
                )
                accounting = aside_accounting.iloc[0:0]
            else:
                summary = properties.summarize_properties(kept)
                accounting = property_failures.property_accounting(
                    kept,
                    kept_records,
                    summary,
                    record=record,
                    module=properties,
                    witnesses=witnesses,
                    n_jobs=arguments.jobs,
                )
            del rows, kept
            replication.release_memory()
            write_spooled_rows(spooled, paths["property-replicates.parquet"])
        finally:
            spooled.unlink(missing_ok=True)
        if not aside.empty:
            print(f"cells below two survivors, read as bound exceeded: {sorted(exhausted)}")
            summary = pd.concat([summary, aside], ignore_index=True)
            accounting = pd.concat([accounting, aside_accounting], ignore_index=True)
        summary = property_failures.correct_properties(summary, accounting, module=properties)
        write_csv(summary, paths["properties.csv"])
        if records is None:
            # A failure file of an earlier run in this directory would outlive a clean run.
            for name in PROPERTY_FAILURE_FILES:
                (out / name).unlink(missing_ok=True)
            return summary, ()
        for message, count in records["message"].value_counts().items():
            print(f"recorded property failure ({count}x): {message}", flush=True)
        write_csv(records, out / property_failures.PROPERTY_FAILURES)
        write_csv(accounting, out / property_failures.PROPERTY_ACCOUNTING)
        write_rows(
            pd.DataFrame(columns=list(replication.WITNESS_COLUMNS))
            if witnesses is None
            else witnesses,
            out / property_failures.PROPERTY_WITNESSES,
            dtype=property_failures.WITNESS_DTYPE,
        )
        return summary, PROPERTY_FAILURE_FILES

    names = ("property-replicates.parquet", "properties.csv", *record.property_artifacts)
    if all(row_file_exists(here / name) for name in names):
        committed = tuple(name for name in PROPERTY_FAILURE_FILES if row_file_exists(here / name))
        for name in (*names, *committed):
            if (out / name).resolve() != (here / name).resolve():
                remove_row_file(out / name)
                for part in row_parts(here / name):
                    (out / part.name).write_bytes(part.read_bytes())
        return None, committed
    if paths["properties.csv"].parent.resolve() == here.resolve():
        raise RuntimeError("skipping the property study needs committed property artefacts")
    # A disposable smoke run has nothing to reuse.  Empty, schema-bearing files keep its
    # manifest complete without pretending the statistical study ran; publication to the
    # committed directory still refuses this state above.
    write_rows(pd.DataFrame(columns=list(PROPERTY_COLUMNS)), paths["property-replicates.parquet"])
    write_csv(pd.DataFrame(columns=["property", "cell", "passed"]), paths["properties.csv"])
    for name in record.property_artifacts:
        write_csv(pd.DataFrame(columns=["property", "cell"]), paths[name])
    return None, ()


def _spool_directory(out: Path) -> Path:
    """Where a row file's CSV text waits on disk: the run's scratch, else the output directory."""
    root = replication.checkpoint_root()
    return out if root is None else root.parent


def _subject_directory(arguments: argparse.Namespace, here: Path) -> Path:
    """Where a reference-only run reads its subject: ``--subject``, else the committed one."""
    subject = getattr(arguments, "subject", None)
    return here if subject is None else Path(subject)


#: Top-level manifest records a reference-only run carries from the committed manifest.
CARRIED_MANIFEST_KEYS = ("generation_mode", "composite", "composite_history")


def _committed_subject_provenance(here: Path) -> dict[str, Any]:
    """The committed subject provenance a reference-only manifest carries forward (B4).

    The subject rows were written by the committed run, so the manifest keeps that run's
    ``generated_with.subject`` and ``study_module_sha256``: re-stamping them would describe
    bytes that never produced those rows.  It keeps :data:`CARRIED_MANIFEST_KEYS` for the same
    reason.
    """
    committed = json.loads((here / "manifest.json").read_text(encoding="utf-8"))
    return {
        "subject_provenance": committed["generated_with"]["subject"],
        "module_hashes": committed["study_module_sha256"],
        # A band rerun's composite record describes how the committed property rows were
        # made; the reference-only run reuses those rows, so it keeps the record.
        "carried": {key: committed[key] for key in CARRIED_MANIFEST_KEYS if key in committed},
    }


#: The manifest configuration key that records the property phase's declared failure bound.
PROPERTY_FAILURE_BOUND_KEY = property_failures.PROPERTY_BOUND_KEY


def _property_failure_bound(
    properties: ModuleType, arguments: argparse.Namespace, here: Path
) -> dict[str, float]:
    """The manifest's ``property_failure_bound`` entry (RM39b2 rev 3 section 6, M1).

    A property run writes the module's ``FAILURE_BOUND`` on every run, ``0.0`` included.  A
    ``--skip-properties`` run reuses the committed property files, so it carries the committed
    manifest's key, or its absence, and never reads the module: the module's bound may have
    changed since those files were written.
    """
    if not arguments.skip_properties:
        return {PROPERTY_FAILURE_BOUND_KEY: float(properties.FAILURE_BOUND)}
    committed = here / "manifest.json"
    if not committed.exists():
        return {}
    configuration = json.loads(committed.read_text()).get("configuration") or {}
    if PROPERTY_FAILURE_BOUND_KEY not in configuration:
        return {}
    return {PROPERTY_FAILURE_BOUND_KEY: float(configuration[PROPERTY_FAILURE_BOUND_KEY])}


def drop_routed(study: ModuleType, failures: pd.DataFrame) -> pd.DataFrame:
    """The independent-performance failures that still gate, after the study's declared routes.

    A study may declare, before its run, rows whose red on the bias clause alone ends in an owner
    row rather than a failed record (``continuous-time-longitudinal``'s exposed rows).  Its
    ``routed_performance(failures)`` returns the failures its routes carry.  The hook can only
    remove rows: each one it returns must be one of ``failures`` and red on the bias clause
    alone, with its coverage floor and SE-ratio band passing, or the run stops.  The table keeps
    the routed rows red, and each is printed.
    """
    routed = study.routed_performance(failures)
    if routed.empty:
        return failures
    if not set(routed.index) <= set(failures.index):
        raise RuntimeError(f"{study.STUDY.slug}: a routed row is not an independent failure")
    clauses = failures.loc[routed.index]
    broad = clauses.loc[
        clauses["bias_equivalent"].astype(bool)
        | ~clauses["coverage_valid"].astype(bool)
        | ~clauses["se_calibrated"].astype(bool)
    ]
    if not broad.empty:
        raise RuntimeError(
            f"{study.STUDY.slug}: a declared route carries only a red on the bias clause alone, "
            f"not:\n{broad.to_string(index=False)}"
        )
    print(
        "routed by declaration (red on the bias clause alone; the claim stays experimental and "
        f"the row goes to an owner row):\n{clauses.to_string(index=False)}",
        flush=True,
    )
    return failures.drop(index=routed.index)


def main(
    study: ModuleType,
    properties: ModuleType,
    *,
    here: Path,
    reference: Reference | None = None,
) -> None:
    """Regenerate one study's committed artefacts, and refuse the run if a gate failed.

    The run holds a host lock on its scratch directory.  Once its artefacts are written, a
    run deletes its scratch and its checkpoints, unless it is a declared run, which keeps them
    for audit.
    """
    refuse_partial(here)
    # A pending comparator runs no reference process: the record pairs no rows, and the
    # manifest records the declared runner bytes.  ``Reference`` is still required, so the
    # pending manifest can name what the later comparator change will run.
    pending = study.STUDY.comparator_state == "pending"
    if pending and reference is None:
        raise RuntimeError(
            f"{study.STUDY.slug} declares a pending comparator "
            f"({study.STUDY.pending_reference}) and passes no Reference, so its manifest "
            "cannot record the declared reference sources"
        )
    declared_reference = reference if pending else None
    arguments = _arguments(study, here, None if pending else reference)
    base = study.STUDY
    if getattr(arguments, "reference_only", False):
        # A pending comparator runs here, on the committed subject rows (X59).
        if reference is None:
            raise RuntimeError(f"{base.slug}: --reference-only needs a Reference to run")
        base = compared_record(study, arguments, here)
        check_comparator_declaration(study, base, arguments)
        declared_reference = None
        print(
            f"reference-only run of {base.reference}: {len(_paired_keys(base, arguments.n))} "
            "paired samples",
            flush=True,
        )
    elif pending:
        reference = None
        print(
            f"comparator {study.STUDY.pending_reference} is pending "
            f"({study.STUDY.pending_reason}): no reference process runs",
            flush=True,
        )
    RUN_NOTES.clear()
    declared = dataclasses.replace(
        base,
        replicates=arguments.replicates,
        n=arguments.n,
        scenario_n=_declared_sizes(base, arguments.n),
        reference_replicates=_prefix_at(base, arguments.replicates),
    )
    key = run_key(declared, reference_environment(study))
    cache = getattr(arguments, "cache", None)
    scratch = Path(cache) if cache else runs_root() / declared.slug / digest(key)[:12]
    scratch.mkdir(parents=True, exist_ok=True)
    context = RunContext(
        record=declared,
        key=key,
        scratch=scratch,
        default_scratch=not cache,
        fresh=getattr(arguments, "fresh", False),
        keep=getattr(arguments, "keep_cache", False),
    )
    print(f"run scratch: {scratch}", flush=True)
    try:
        with host_lock(scratch):
            _claim_scratch(scratch, key, fresh=context.fresh)
            token = _ACTIVE.set(context)
            try:
                with replication.checkpoints(scratch / CHECKPOINTS):
                    _regenerate(
                        study,
                        properties,
                        arguments,
                        here,
                        reference,
                        context,
                        declared_reference=declared_reference,
                        base_record=base,
                    )
            finally:
                _ACTIVE.reset(token)
    finally:
        if context.completed:
            cleanup(context)


def _prefix_at(record: StudyRecord, replicates: int) -> dict[str, int]:
    """The declared paired prefixes, each cut to a run of ``replicates`` replicates.

    A run below the declared count (a smoke) pairs no more replicates than it fits; the
    declared run keeps every prefix as declared, which is never above its count.
    """
    return {name: min(count, replicates) for name, count in record.reference_replicates.items()}


def _regenerate(
    study: ModuleType,
    properties: ModuleType,
    arguments: argparse.Namespace,
    here: Path,
    reference: Reference | None,
    context: RunContext,
    *,
    declared_reference: Reference | None = None,
    base_record: StudyRecord | None = None,
) -> None:
    out = arguments.output
    out.mkdir(parents=True, exist_ok=True)
    base = study.STUDY if base_record is None else base_record
    reference_only = getattr(arguments, "reference_only", False)
    record = dataclasses.replace(
        base,
        replicates=arguments.replicates,
        n=arguments.n,
        scenario_n=_declared_sizes(base, arguments.n),
        reference_replicates=_prefix_at(base, arguments.replicates),
        artifacts=out,
    )
    skip_reference = getattr(arguments, "skip_reference", False)
    if skip_reference and record.extra_artifacts:
        raise RuntimeError(
            "--skip-reference cannot rebuild study-specific extra artifacts: the standard "
            "replicate file intentionally omits their source columns"
        )
    # The refusal above covers every hook owner today, because each one also declares an
    # extra artefact.  Nothing enforces that coincidence, and ``tests/`` is not type checked,
    # so the missing file would otherwise reach the hook as ``None`` against a ``Path``
    # annotation and fail inside ``pd.read_csv`` on a message about the file rather than
    # about the flag that removed it.  Refuse the pair here, before any fit runs.
    if skip_reference and hasattr(study, "reference_artifacts"):
        raise RuntimeError(
            f"--skip-reference runs no reference process, so {record.slug} has no "
            "reference-result file for its reference_artifacts hook to read"
        )
    raised = failures.raised_after_failures(here, record)
    if raised:
        raise RuntimeError(
            f"{record.slug} declares a higher failure bound for {raised} than the committed run "
            "that recorded their failures applied; a bound is never raised after a run has "
            "shown failures"
        )
    if not arguments.skip_properties and property_failures.raised_after_failures(
        here, float(properties.FAILURE_BOUND)
    ):
        raise RuntimeError(
            f"{record.slug} declares FAILURE_BOUND {properties.FAILURE_BOUND}, above the bound of "
            "the committed property run that recorded failures; a bound is never raised after a "
            "run has shown failures"
        )
    print(f"regenerating {record.name}: {record.replicates} x n={record.n}", flush=True)
    if record.scenario_n:
        print(f"scenario sizes: {dict(record.scenario_n)}", flush=True)
    scratch = context.scratch
    if reference_only:
        phase = _reference_only_phase(study, record, arguments, here, scratch)
    elif getattr(arguments, "reuse_subject", False):
        phase = _committed_subject(study, arguments, here)
    else:
        phase = _python_phase(study, arguments, scratch)
        if reference is not None and not skip_reference:
            _full_run_reference_inputs(study, record, arguments, scratch, phase)
    rows = phase.rows
    declared_counts: dict[str, int] = {}
    if reference is not None:
        rows = pd.concat(
            [phase.rows, _reference_rows(study, reference, arguments, here, phase, record)],
            ignore_index=True,
        )
        # The cap's cuts, before any reader counts the paired replicates.
        declared_counts = {
            name: record.replicates_of(str(record.reference), name) for name in phase.capped
        }
        record = capped_record(record, phase.capped)
    reference_extra_frames: dict[str, pd.DataFrame] = {}
    if reference is not None and hasattr(study, "reference_artifacts"):
        reference_extra_frames = study.reference_artifacts(
            reference=reference,
            here=here,
            samples=phase.paths["samples.csv.gz"],
            truths_path=phase.paths["truth.csv"],
            reference_results=phase.reference_results,
            output=scratch,
            cores=(getattr(arguments, "reference_jobs", None) or arguments.jobs),
        )

    extra_frames = dict(reference_extra_frames)
    row_extra_frames = study.extra_artifacts(rows) if hasattr(study, "extra_artifacts") else {}
    overlap = set(extra_frames) & set(row_extra_frames)
    if overlap:
        raise RuntimeError(
            f"duplicate extra artifacts from reference and row hooks: {sorted(overlap)}"
        )
    extra_frames.update(row_extra_frames)
    if set(extra_frames) != set(record.extra_artifacts):
        raise RuntimeError(
            f"{record.slug} produced extra artifacts {sorted(extra_frames)}, "
            f"expected {sorted(record.extra_artifacts)}"
        )
    for column in REPLICATE_COLUMNS:
        if column not in _TEXT_COLUMNS:
            rows[column] = pd.to_numeric(rows[column], errors="raise")
    rows = rows.loc[:, list(REPLICATE_COLUMNS)].sort_values(
        ["scenario", "replicate", "estimand", "implementation"], ignore_index=True
    )
    recorded = phase.recorded(record)
    validate_replicates(rows, record=record, failures=recorded)

    optional = () if recorded is None else OPTIONAL_ARTIFACT_NAMES
    # A failure file of an earlier run in this directory would outlive a clean run.  The
    # removal waits until here because ``--skip-reference`` reads the committed failure file.
    for name in set(OPTIONAL_ARTIFACT_NAMES) - set(optional):
        (out / name).unlink(missing_ok=True)
    artifact_names = (
        *artifact_names_of(record),
        *record.extra_artifacts,
        *record.property_artifacts,
        *optional,
    )
    paths = {name: out / name for name in artifact_names}
    write_rows(rows, paths["replicates.parquet"])
    summaries = summarize(rows, truth_varies=record.truth_varies_by_replicate)
    write_csv(summaries, paths["summary.csv"])
    performance = independent_performance_tests(rows, record=record, n_jobs=arguments.jobs)
    accounting = failures.truth_accounting(rows, recorded, record=record, n_jobs=arguments.jobs)
    performance = failures.correct_performance(performance, accounting)
    write_csv(performance, paths["performance-tests.csv"])
    paired = (
        empty_equivalence()
        if reference is None
        else equivalence(rows, summaries, performance, record=record, n_jobs=arguments.jobs)
    )
    paired_accounting = failures.paired_accounting(
        rows, recorded, record=record, n_jobs=arguments.jobs
    )
    paired = failures.correct_paired(paired, paired_accounting)
    write_csv(paired, paths["equivalence.csv"])
    accounting = pd.concat(
        [
            frame
            for frame in (
                accounting,
                paired_accounting,
                failures.hook_accounting(study, recorded, extra_frames, record=record),
            )
            if not frame.empty
        ]
        or [pd.DataFrame(columns=list(failures.ACCOUNTING_COLUMNS))],
        ignore_index=True,
    )
    if recorded is not None:
        write_csv(recorded, paths[failures.FAILURES])
        write_csv(accounting, paths[failures.ACCOUNTING])
    for name, frame in extra_frames.items():
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".csv.gz") else None
        write_csv(frame, paths[name], compression=compression)
    declaration = getattr(study, "PARITY", None)
    parity_table: pd.DataFrame | None = None
    if reference is not None and declaration is not None:
        # X59: the exact gates read every paired replicate; the margins rows above describe.
        inputs = parity_inputs(phase)
        if phase.capped:
            # A cut scenario's plug-ins beyond its kept prefix pair nothing.
            kept = (
                inputs["scenario"]
                .map(lambda name: phase.capped.get(str(name), math.inf))
                .astype(float)
            )
            inputs = inputs.loc[inputs["replicate"] < kept].reset_index(drop=True)
        if getattr(arguments, "reference_prefix", None) is not None:
            declaration = parity.smoke_declaration(declaration)
        parity_table = parity.parity_table(
            rows, inputs, record=record, declaration=declaration, capped=phase.capped
        )
        write_csv(inputs, out / "parity-replicates.csv")
        write_csv(parity_table, out / "parity.csv")
        artifact_names = (*artifact_names, *PARITY_ARTIFACTS)

    if arguments.primary_only:
        print(performance.to_string(index=False))
        print(paired.to_string(index=False))
        if parity_table is not None:
            print(parity_table.to_string(index=False))
        print(
            "primary-only probe: no property artefacts or publishable manifest were written",
            flush=True,
        )
        context.completed = True
        return

    property_summary, property_failure_names = _property_artifacts(
        properties, arguments, here, paths, record
    )
    # The list is complete only now: the property phase decides whether its failure files
    # exist.
    artifact_names = (*artifact_names, *property_failure_names)
    check_rows = getattr(study, "check_rows", None)
    if check_rows is not None and property_summary is not None:
        # A study's own reproduction check, before the manifest: a raise publishes nothing.
        property_rows = read_rows(paths["property-replicates.parquet"])
        RUN_NOTES.extend(
            check_rows(rows, property_rows, summary=summaries, property_summary=property_summary)
        )

    reference_metadata = dict(getattr(study, "REFERENCE_METADATA", None) or {})
    if phase.capped:
        reference_metadata["cap"] = cap_record(
            declared_counts, phase.capped, parity_table, arguments.reference_deadline
        )
        for line in reference_metadata["cap"]["limits"]:
            print(f"limit: {line}", flush=True)
    environment = reference_environment(study)
    if reference is not None and environment:
        reference_metadata["environment"] = environment
    if reference_only:
        # The subject's module hashes are the committed run's; the bytes that drew this run's
        # comparator inputs are today's, and are recorded beside the reference.
        reference_metadata["input_module_sha256"] = dict(
            sorted(
                {
                    _repository_name(Path(str(study.__file__))): _file_sha(
                        Path(str(study.__file__))
                    ),
                    **study_module_hashes(record),
                }.items()
            )
        )
    write_manifest(
        out / "manifest.json",
        record,
        [out / name for name in artifact_names],
        reference_files=(
            reference.files(here)
            if reference is not None
            else (() if declared_reference is None else declared_reference.files(here))
        ),
        reference_metadata=reference_metadata or None,
        configuration={
            **dict(study.CONFIGURATION or {}),
            **_property_failure_bound(properties, arguments, here),
        },
        **(
            _committed_subject_provenance(_subject_directory(arguments, here))
            if reference_only
            else {}
        ),
    )
    context.completed = True

    independent_failures = performance.loc[~performance["passed"]]
    if hasattr(study, "routed_performance"):
        independent_failures = drop_routed(study, independent_failures)
    if reference is not None and record.accepted_reference_failure:
        independent_failures = independent_failures.loc[
            independent_failures["implementation"] != record.reference
        ]
    gates: dict[str, pd.DataFrame | None] = {
        "independent performance": independent_failures,
        # Both columns, not just ``passed``: a family whose claim spans its cells records that
        # verdict in ``property_passed`` alone, so gating on the per-row column would let a
        # failed joint claim through while every row read green.
        # A record with no property family (the X59 parity records) writes an empty summary
        # with no columns; it has no property verdict to fail.
        "statistical property": None
        if property_summary is None
        else property_summary
        if property_summary.empty
        else property_summary.loc[
            ~property_summary["passed"] | ~property_summary["property_passed"]
        ],
    }
    if reference is not None:
        # A descriptive paired comparison states no verdict, so it gates nothing.  The
        # reference's own truth rows still gate below.
        if record.paired_role == "gated":
            gates["paired similarity and non-inferiority"] = paired.loc[~paired["passed"]]
        # The subject's own verdict is gated unconditionally above.  This one is about the
        # *comparator*, and a study may declare in advance that its comparator fails its own
        # truth gates while remaining a usable similarity and non-inferiority reference --
        # see ``StudyRecord.accepted_reference_failure``.  Without the declaration the run
        # still refuses, so an unannounced reference regression cannot pass silently.
        if not record.accepted_reference_failure:
            gates["reference validity"] = paired.loc[~paired["reference_valid"]]
        elif paired["reference_valid"].all():
            raise RuntimeError(
                f"{record.slug} declares an accepted reference failure "
                f"({record.accepted_reference_failure!r}) but every reference row is valid; "
                f"remove the declaration rather than carrying a stale exception"
            )
    if hasattr(study, "scientific_failures"):
        hook_gates = study.scientific_failures(extra_frames)
        if recorded is not None and hasattr(study, "account_failures"):
            # The hook reads the surviving rows only, so a failed fit is invisible to it or a
            # gap to its coverage check.  Its accounting rows apply the same thresholds with
            # the failed fits counted, and they gate under "failure accounting" below.
            for name, frame in hook_gates.items():
                if not frame.empty:
                    print(f"{name} (gated by failure accounting):\n{frame.to_string(index=False)}")
        else:
            gates.update(hook_gates)
    accounted = failures.red(accounting)
    if reference is not None and record.accepted_reference_failure:
        # The declared exception covers the reference's own truth cells, under their
        # accounting as under their verdict.
        accounted = accounted.loc[
            ~(
                (accounted["table"] == "performance")
                & (accounted["implementation"] == record.reference)
            )
        ]
    gates["failure accounting"] = accounted
    if parity_table is not None:
        gates["exact parity"] = parity.failed_gates(parity_table)
    reported = {
        name: frame for name, frame in gates.items() if frame is not None and not frame.empty
    }
    if reported and record.publication_policy == "gated" and not arguments.allow_failures:
        raise RuntimeError(
            "\n\n".join(
                f"{name} gates failed:\n{frame.to_string(index=False)}"
                for name, frame in reported.items()
            )
        )
    if reported and record.publication_policy == "reporting":
        print(
            "reporting policy: published scientific failures:\n"
            + "\n\n".join(
                f"{name}:\n{frame.to_string(index=False)}" for name, frame in reported.items()
            ),
            flush=True,
        )
    print(f"wrote {len(artifact_names)} artefacts and a manifest to {out}", flush=True)
