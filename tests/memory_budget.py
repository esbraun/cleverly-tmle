"""The memory each test uses, what it leaves behind, and the CI gate on both.

A CI ``tests`` shard runs four xdist workers on a 16 GB runner. When the workers' resident sets
sum close to that, the longitudinal memory guard (``cleverly.longitudinal._memory_guard``)
refuses a fit whose predicted peak exceeds the memory available, which is what it is for, and
the shard fails on whichever guarded test came next; past it, the runner is killed with no
log. So the suite keeps each worker small:

* nothing large is loaded at import, because collection imports every test module of the shard's
  tier in every worker, whatever the worker's shard runs;
* after each test the Arrow memory pool returns its freed pages (:func:`release_arrow_pool`).
  pandas holds string columns in Arrow, and pyarrow's mimalloc pool keeps what it frees: one
  read of a study's six million property rows left 3.5 GB resident in the worker for the rest
  of the run;
* a test that needs more than :data:`LIMIT_MIB` over its start is listed in :data:`HEAVY`, and
  the listed tests run one at a time on a machine: each holds a file lock
  (:data:`LOCK_FILE`) through its setup, call and teardown, so two of them never peak together
  in two workers;
* a test whose fit a memory guard would refuse beside a listed one is in :data:`GUARDED`, and
  holds the same lock;
* :func:`check` fails a run in which a test not in :data:`HEAVY` raised its worker's resident
  set by more than :data:`LIMIT_MIB`.

:class:`Recorder` writes the readings when ``CLEVERLY_MEMORY_REPORT`` names a directory: each
process (every xdist worker, or the main one) appends one tab-separated line per test to
``<dir>/<worker>.tsv``, with the time the test ended, its node id, and its resident set in MiB
before setup, at its peak over setup, call and teardown, and after teardown. The peak is
``VmHWM``, which writing ``5`` to ``/proc/self/clear_refs`` resets before each test, so it is the
test's own high-water mark. Linux only; elsewhere nothing is written.

``python -m tests.memory_budget <dir>`` prints the largest peaks and the largest growths a test
left behind, and exits non-zero when :func:`check` fails.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import pytest

__all__ = [
    "ENV",
    "GUARDED",
    "HEAVY",
    "LIMIT_MIB",
    "LOCK_FILE",
    "Reading",
    "Recorder",
    "check",
    "heavy",
    "read",
    "release_arrow_pool",
    "takes_turns",
]

#: The directory the readings go to; unset, nothing is recorded.
ENV = "CLEVERLY_MEMORY_REPORT"

#: The most one test may raise its worker's resident set over its start, in MiB. Four workers at
#: their resting size of about 2.5 GB, with one test at this limit on each, fit a 16 GB runner
#: with the margin the memory guard's own prediction needs.
LIMIT_MIB = 1536


#: The tests that need more than :data:`LIMIT_MIB` over their start, each with the largest rise
#: measured on a CI runner, in MiB. A key names one test, or with a trailing ``[`` every case of
#: a parametrized test. The node id is the one without the ``@group`` suffix.
HEAVY: dict[str, int] = {
    "tests/unit/test_interval_audit.py::test_each_screen_row_recomputes_from_the_committed_rows"
    "[few-cluster-floor-tmle]": 5827,
    "tests/unit/test_interval_audit.py::test_each_screen_row_recomputes_from_the_committed_rows"
    "[few-cluster-arm-means-cross-fitted-ltmle]": 1699,
    # The clustered arm study's property rows, on the CI runner.
    "tests/unit/test_interval_audit.py::test_each_screen_row_recomputes_from_the_committed_rows"
    "[clustered-arm-reference]": 2095,
    # The arm-mean study's property rows: the screen's columns of every verified cell, then the
    # judged groups' rows, read whole. Measured on a 4-core cloud machine.
    "tests/unit/test_interval_audit.py::test_each_screen_row_recomputes_from_the_committed_rows"
    "[few-cluster-arm-means]": 2338,
    "tests/unit/test_few_cluster_adaptive_design.py::test_the_l2_truth_agrees_across_resolutions": (
        4871
    ),
    "tests/unit/test_band_rerun.py::test_the_post_fit_path_publishes_the_committed_bytes[": 3486,
    "tests/unit/test_band_scale.py::"
    "test_every_committed_band_row_is_its_statistic_inside_its_critical_value": 3458,
    "tests/unit/test_band_rerun.py::test_every_planned_study_smokes_on_the_smoke_stream[": 3240,
    "tests/unit/test_adaptive_tmle_trial_design.py::"
    "test_the_projection_quadrature_is_converged_on_a_fitted_dictionary": 3128,
    "tests/unit/test_method_evidence.py::TestArtifacts::"
    "test_the_replication_file_satisfies_the_shared_contract[few-cluster-floor-tmle]": 2427,
    "tests/unit/test_method_evidence.py::TestArtifacts::"
    "test_the_row_files_are_parquet_and_the_writer_reproduces_them[few-cluster-floor-tmle]": 2370,
    "tests/unit/test_method_evidence.py::TestPublishedVerdicts::"
    "test_paper_property_verdicts_are_recomputed_from_the_replication_rows"
    "[few-cluster-floor-tmle]": 2978,
    # The coefficient-bound study's 832,000 property rows of 39 columns, rewritten whole. Every other
    # test of the study stays below 1,200 MiB.
    "tests/unit/test_method_evidence.py::TestArtifacts::"
    "test_the_row_files_are_parquet_and_the_writer_reproduces_them[msm-cumulative-bound]": 2025,
    # The arm-mean study's property rows, read whole by the artifact, verdict, gap and truth checks.
    "tests/unit/test_method_evidence.py::TestArtifacts::"
    "test_the_row_files_are_parquet_and_the_writer_reproduces_them[few-cluster-arm-means]": 2124,
    "tests/unit/test_method_evidence.py::TestPublishedVerdicts::"
    "test_paper_property_verdicts_are_recomputed_from_the_replication_rows"
    "[few-cluster-arm-means]": 2424,
    "tests/unit/test_method_evidence.py::TestPropertyFailures::"
    "test_the_records_explain_every_gap_in_the_property_rows[few-cluster-arm-means]": 1923,
    "tests/unit/test_method_evidence.py::TestPropertyTruthsAreTheDeclaredLawsOwn::"
    "test_each_committed_truth_is_the_declared_laws_integral[few-cluster-arm-means]": 1558,
    # The clustered arm study's property rows, read whole to recompute its verdicts, on the CI runner.
    "tests/unit/test_method_evidence.py::TestPublishedVerdicts::"
    "test_paper_property_verdicts_are_recomputed_from_the_replication_rows"
    "[clustered-arm-reference]": 2696,
    # The 3.2 million property rows of the study, read whole to recompute its verdicts; 1,408
    # MiB on a 4-core cloud machine, 1,551 on the CI runner.
    "tests/unit/test_method_evidence.py::TestPublishedVerdicts::"
    "test_paper_property_verdicts_are_recomputed_from_the_replication_rows"
    "[few-cluster-arm-means-cross-fitted-ltmle]": 1551,
    # The 3.4 million property rows of the study, read whole to recompute its verdicts.
    "tests/unit/test_method_evidence.py::TestPublishedVerdicts::"
    "test_paper_property_verdicts_are_recomputed_from_the_replication_rows"
    "[snmm-clustered-thin]": 1857,
    # The 1.8 million property rows of the study, read whole to recompute its verdicts.
    "tests/unit/test_method_evidence.py::TestPublishedVerdicts::"
    "test_paper_property_verdicts_are_recomputed_from_the_replication_rows"
    "[ovb-limit-default-level]": 1840,
    # One pair of readings in four of the study, 2.2 million property rows, on the CI runner.
    "tests/unit/test_method_evidence.py::TestPublishedVerdicts::"
    "test_paper_property_verdicts_are_recomputed_from_the_replication_rows"
    "[projection-thin-cells]": 1948,
    # The 1.6 million property rows of the study, whose gates are judged again; 1,721 and 1,790 MiB
    # on two CI runs.
    "tests/unit/test_method_evidence.py::TestPublishedVerdicts::"
    "test_no_property_row_publishes_another_row_s_verdict[working-model-few-events]": 1790,
    # The same rows, read whole to recompute the verdicts.
    "tests/unit/test_method_evidence.py::TestPublishedVerdicts::"
    "test_paper_property_verdicts_are_recomputed_from_the_replication_rows"
    "[working-model-few-events]": 1590,
    # The 5.4 million property rows of the study, read whole to recompute its verdicts and its
    # failure accounting, on a 4-core cloud machine.
    "tests/unit/test_method_evidence.py::TestPublishedVerdicts::"
    "test_paper_property_verdicts_are_recomputed_from_the_replication_rows"
    "[ovb-limit-plain]": 3498,
    "tests/unit/test_method_evidence.py::TestPropertyFailures::"
    "test_each_shared_rule_reproduces_the_committed_verdicts[ovb-limit-plain]": 2136,
    "tests/unit/test_method_evidence.py::TestPropertyFailures::"
    "test_each_paired_clause_reads_one_positive_and_one_control[ovb-limit-plain]": 2121,
    "tests/unit/test_method_evidence.py::TestPropertyFailures::"
    "test_each_se_ratio_candidate_at_no_loss_reproduces_the_published_ratio[ovb-limit-plain]": 2120,
    # The longitudinal inverse-weight calibration study's rows, read whole and rewritten to check
    # the writer: +1512 MiB on main 21e74e26, +1537 and +1538 on #1010 and #1011, and 1,566 and
    # 1,570 MiB on two later CI runs.
    "tests/unit/test_method_evidence.py::TestArtifacts::"
    "test_the_row_files_are_parquet_and_the_writer_reproduces_them"
    "[inverse-weight-calibration-longitudinal]": 1570,
    # The 9.6 million property rows of the study, a table's own columns at a time; 1,877 MiB on a
    # 4-core cloud machine.
    "tests/unit/test_projection_thin_cells_design.py::"
    "test_the_committed_run_kept_the_declared_fits_and_its_tables_recompute": 1877,
    # The paths of the study's 1.9 million checkpoints, on the CI runner.
    "tests/unit/test_projection_thin_cells_design.py::"
    "test_the_rerun_fits_the_selected_keys_and_no_other": 1635,
    # The longitudinal floor study's summary, looks and moments, read whole, and its audit rows in
    # batches; 1,681 MiB on a 4-core cloud machine.
    "tests/unit/test_few_cluster_longitudinal_committed_record.py::"
    "test_a_committed_record_is_its_moments[s-l2]": 1681,
    # The S1 design test's exact quadrature readings of both families.
    "tests/unit/test_two_phase_tmle_design.py::test_the_exact_readings": 1717,
    "tests/unit/test_mtp_pricing_design.py::test_the_derived_controls_expected_ratio[dose_quantile]": (
        1561
    ),
    # A law's g-formula at order 32, integrated whole and split at the cuts, on the CI runner.
    "tests/unit/test_parametric_gformula_design.py::"
    "test_the_split_quadrature_integrates_a_smooth_function_as_gauss_hermite_does": 1588,
    # The property differential's cases, which read every subject's rows. Until they moved into
    # its ``pytest_generate_tests`` every worker built them while collecting.
    "tests/unit/test_method_evidence.py::TestPropertyDifferential::"
    "test_the_differential_lists_every_committed_study": 2944,
    "tests/unit/test_method_evidence.py::TestPropertyDifferential::"
    "test_the_differential_runs_every_perturbation": 2944,
}

#: The tests that raise their worker by less than :data:`LIMIT_MIB` but whose fit asks a memory
#: guard for most of a GiB or more, each with the guard's prediction in MiB. Beside a
#: :data:`HEAVY` test a runner can have less than that free, and the guard then refuses the fit.
#: So these hold the same lock.
GUARDED: dict[str, int] = {
    # Refused with 1,012 and 945 MiB free on two CI runs, beside the clustered arm study's screen.
    "tests/unit/test_rm18_comparator_density_diagnostic.py::"
    "test_one_refit_reproduces_its_committed_rows": 1086,
    # The same fit in the same module, refused with 1,073 MiB free.
    "tests/unit/test_rm18_comparator_density_diagnostic.py::"
    "test_one_committed_analytic_row_retargets_again": 1086,
}

#: The lock a :data:`HEAVY` or :data:`GUARDED` test holds while it runs: one per machine, so the
#: workers of a run, and any other run on the machine, take turns.
LOCK_FILE = (
    Path(tempfile.gettempdir())
    / f"cleverly-heavy-tests-{os.getuid() if hasattr(os, 'getuid') else 0}.lock"
)


def _listed(nodeid: str, table: dict[str, int]) -> bool:
    bare = nodeid.rsplit("@", 1)[0] if nodeid.rfind("@") > nodeid.rfind("]") else nodeid
    return any(bare == key or (key.endswith("[") and bare.startswith(key)) for key in table)


def heavy(nodeid: str) -> bool:
    """Whether ``nodeid`` (with or without its ``@group`` suffix) names a :data:`HEAVY` test."""
    return _listed(nodeid, HEAVY)


def takes_turns(nodeid: str) -> bool:
    """Whether the test holds :data:`LOCK_FILE`: it is :data:`HEAVY` or :data:`GUARDED`."""
    return heavy(nodeid) or _listed(nodeid, GUARDED)


def release_arrow_pool() -> None:
    """Return the pages the Arrow memory pool has freed to the operating system."""
    pyarrow = sys.modules.get("pyarrow")
    if pyarrow is not None:
        pyarrow.default_memory_pool().release_unused()


def _status(key: str) -> int | None:
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith(key):
                    return int(line.split()[1]) // 1024
    except OSError:
        return None
    return None


def _reset_peak() -> bool:
    """Reset ``VmHWM`` to the current resident set; whether the kernel allowed it."""
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as handle:
            handle.write("5")
    except OSError:
        return False
    return True


def _lock() -> IO[str] | None:
    """Hold :data:`LOCK_FILE` until the returned file is closed; ``None`` without ``fcntl``."""
    try:
        import fcntl
    except ImportError:  # Windows: the CI runners are Linux, and a local run waits for nothing
        return None
    try:
        handle = open(LOCK_FILE, "a", encoding="ascii")  # noqa: SIM115 - held across the test
    except OSError:  # an unwritable temporary directory: run without taking turns
        return None
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


class Recorder:
    """The pytest plugin that releases the Arrow pool after each test and records its memory."""

    def __init__(self, directory: str | None) -> None:
        self.directory = None if directory is None else Path(directory)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(
        self, item: pytest.Item, nextitem: pytest.Item | None
    ) -> Iterator[None]:
        """Release the pool after the test, then append its reading."""
        lock = _lock() if takes_turns(item.nodeid) else None
        try:
            before = None if self.directory is None else _status("VmRSS:")
            if before is not None and not _reset_peak():
                before = None  # without a reset, VmHWM is the worker's peak, not the test's
            yield
            release_arrow_pool()
        finally:
            if lock is not None:
                lock.close()
        if self.directory is None or before is None:
            return
        peak, after = _status("VmHWM:"), _status("VmRSS:")
        worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
        self.directory.mkdir(parents=True, exist_ok=True)
        with open(self.directory / f"{worker}.tsv", "a", encoding="utf-8") as handle:
            handle.write(f"{time.time():.0f}\t{item.nodeid}\t{before}\t{peak}\t{after}\n")


@dataclass(frozen=True)
class Reading:
    """One test's memory on one worker, in MiB."""

    worker: str
    nodeid: str
    before: int
    peak: int
    after: int

    @property
    def rise(self) -> int:
        """How far the test raised the resident set over its start."""
        return self.peak - self.before

    @property
    def kept(self) -> int:
        """How much more the worker held after the test than before it."""
        return self.after - self.before


def read(directory: Path) -> list[Reading]:
    """Every reading under ``directory``, worker by worker in the order the tests ran."""
    out = []
    for path in sorted(directory.glob("*.tsv")):
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = line.split("\t")
            if len(fields) != 5 or not all(field.isdigit() for field in fields[2:]):
                continue  # a line cut short by a worker that died while writing it
            _, nodeid, before, peak, after = fields
            out.append(Reading(path.stem, nodeid, int(before), int(peak), int(after)))
    return out


def check(readings: list[Reading], limit: int = LIMIT_MIB) -> list[Reading]:
    """The readings of tests not in :data:`HEAVY` whose rise exceeds ``limit`` MiB.

    The run passes when there are none.
    """
    return [r for r in readings if r.rise > limit and not heavy(r.nodeid)]


def _report(directory: Path, top: int = 25) -> int:
    readings = read(directory)
    if not readings:
        print("no memory readings")
        return 0
    print(f"largest rises over a test's start (MiB), of {len(readings)} tests:")
    for r in sorted(readings, key=lambda r: -r.rise)[:top]:
        print(f"  {r.rise:+6d} to {r.peak:6d}  {r.worker}  {r.nodeid}")
    print("largest growths a test left behind (MiB):")
    for r in sorted(readings, key=lambda r: -r.kept)[:top]:
        print(f"  {r.kept:+6d} to {r.after:6d}  {r.worker}  {r.nodeid}")
    print("largest resident set of each worker (MiB):")
    for worker in sorted({r.worker for r in readings}):
        mine = [r for r in readings if r.worker == worker]
        largest = max(mine, key=lambda r: r.peak)
        print(f"  {worker}: {mine[0].before} at start, {largest.peak} at {largest.nodeid}")
    light = sorted(
        {r.nodeid for r in readings if heavy(r.nodeid)}
        - {r.nodeid for r in readings if heavy(r.nodeid) and r.rise > LIMIT_MIB // 2}
    )
    for nodeid in light:
        print(f"note: {nodeid} is in HEAVY but rose less than {LIMIT_MIB // 2} MiB on this run")
    over = check(readings)
    for r in over:
        print(
            f"FAILED {r.nodeid} raised its worker's memory by {r.rise} MiB, over the "
            f"{LIMIT_MIB} MiB a test may use (tests/memory_budget.py): load less at once, read "
            "the rows in blocks, or list the test in HEAVY with its measured rise"
        )
    return 1 if over else 0


if __name__ == "__main__":  # pragma: no cover - a shell entry point
    sys.exit(_report(Path(sys.argv[1])))
