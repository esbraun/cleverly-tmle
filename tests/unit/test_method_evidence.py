"""Every registered method-evidence study, against its committed artefacts.

Parametrized over :func:`~tests.studies.evidence.registry.registered` rather than written
per study: a method that declares a :class:`~tests.studies.evidence.registry.StudyRecord`
inherits the completeness checks, the recomputation, the published verdicts and the negative
controls without a line of new test code.

Everything deterministic -- the summaries, the Student and exact binomial intervals, and the
verdicts those endpoints imply -- is recomputed here from the replication rows.  Re-executing an
estimator or property study belongs to the affected registered study's regeneration command.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import io
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import stats

from tests.documents import pipe_table
from tests.studies.evidence import (
    ci_scope,
    descriptions,
    failures,
    property_failures,
    property_verdicts,
    replication,
    verification,
)
from tests.studies.evidence.claims import (
    citation,
    load,
    quantities,
    repeat_stability_gated,
    targeting_displacement,
    thresholds,
    value,
)
from tests.studies.evidence.comparison import equivalence
from tests.studies.evidence.document import (
    _CLOSE,
    _OPEN,
    ACCURACY_COLUMNS,
    AGREEMENT_COLUMNS,
    GENERATED,
    PENDING_LABEL,
    PROPERTY_COLUMNS,
    RESULT_STUDIES,
    _result_blocks,
    _section,
    render,
)
from tests.studies.evidence.inference import clopper_pearson, student_interval
from tests.studies.evidence.manifest import (
    COMPACT_BYTES,
    comparator_findings,
    csv_text,
    read_row_columns,
    read_rows,
    row_file_exists,
    row_parts,
    write_rows,
)
from tests.studies.evidence.performance import independent_performance_tests, summarize
from tests.studies.evidence.properties import TRUTH_ABSOLUTE_FLOOR
from tests.studies.evidence.red_cells import ACCEPTED_BY_EXCEPTION, OWNERS
from tests.studies.evidence.registry import (
    ROOT,
    StudyRecord,
    property_record_files,
    registered,
)
from tests.studies.evidence.schema import (
    INFERENCE_SCALES,
    truth_on_inference_scale,
    validate_replicates,
)
from tests.studies.evidence.seeds import replicate_seed
from tests.studies.evidence.study_imports import module_path, study_specific_imports

STUDIES = registered()
IDS = [study.slug for study in STUDIES]
STUDY_BY_SLUG = {study.slug: study for study in STUDIES}
#: The words a comparator-backed row starts its `cleverly` vs canonical cell with.
COMPARATOR_LABEL = "comparator-backed"
#: What a comparator-backed row with no property cells says in its theory-properties cell.
NO_PROPERTY_CELLS = "0/0 cells; the row rests on the comparison and the truth tests"


def _on_the_grid(study: StudyRecord) -> bool:
    """Whether the validation grid lists the study: it declares property cells or a reference."""
    return bool(study.property_cells) or study.reference is not None


#: The studies the validation grid lists.
VALIDATION_STUDIES = tuple(study for study in STUDIES if _on_the_grid(study))

#: Off-grid studies that keep the ``gated`` policy their manifest records, each with the reason
#: and what would put the method on the grid.  An off-grid study is otherwise ``reporting``: a
#: gated verdict that no grid row carries validates no method, so each entry names a method with
#: no validation row.  The manifest records the policy of the run, so the entry leaves only when
#: the study is regenerated as ``reporting`` or with property cells, or a comparator-backed record
#: puts the method on the grid.
GATED_OFF_GRID: dict[str, str] = {
    "adaptive-tmle-trial": (
        "its primary coverage tests and its controls (controls.csv, through its own "
        "scientific_failures hook) gated the declared run of 99eb159e, but it declared no "
        "property cell, and the R atmle pairing record is declared and not run, so "
        "AdaptiveTMLEMethod has no grid row"
    ),
    "continuous-survival-variance": (
        "its 48 median and upper-quartile rows of four cells gated the declared run of 0cb80a56, "
        "and its ship rule, controls and floors are computed from the primary rows "
        "(ship-rule.csv, floors.csv), not from a property family. It declares no property cell "
        "and no comparator, so the switched variance has no grid row of its own"
    ),
    "continuous-survival-early-interval": (
        "its 48 median and upper-quartile rows of four cells gated the declared run of 646e7bc4 "
        "under the candidate t interval, and its ship rule and controls are computed from the "
        "stored readings (ship-rule.csv, variant-readings.csv), not from a property family. It "
        "declares no property cell and no comparator, and the t did not ship, so it has no grid "
        "row"
    ),
    "continuous-survival-bootstrap": (
        "its 12 percentile rows at the median and upper quartile gated the declared run of "
        "f43bf6af by the primary rule; its calibration rule, shrunk-SE control, paired Wald "
        "readings and first quartile are reported tables with no verdict, not a property family. "
        "It declares no property cell and no comparator, so the bootstrap has no grid row"
    ),
    "continuous-time-longitudinal": (
        "its 48 primary rows, its mechanism_correct rows, the plug-in control and its "
        "calibration rows with their shrunk-SE controls gated the declared run of 627986d3 "
        "(through its own scientific_failures hook for all but the primary rows), and its "
        "support floors are computed from the primary rows (floors.csv), not from a property "
        "family. It declares no property cell and no comparator, so ContinuousLongitudinalTMLE "
        "has no grid row"
    ),
    "adaptive-tmle-selective": (
        "its primary coverage tests gated the declared run of c6f9e51c (artifacts at 8f2a91a5), "
        "and its one red row, the s6_cv bias leg, is accepted by the named exception in "
        "red_cells.ACCEPTED_BY_EXCEPTION. It declared no property cell and no comparator, so "
        "AdaptiveTMLEMethod has no grid row"
    ),
}

#: Mutation controls only need a verdict to flip, not a published endpoint, so they run the
#: resampling at a fraction of the published budget.
CONTROL_BOOTSTRAP = 2_000

#: Where a result-neutral edit to a hashed reference source is declared, instead of being hidden
#: by rewriting the manifest that recorded the bytes which actually ran.
REVISIONS = ROOT / "tests" / "canonical" / "provenance-revisions.md"
REVISION_COLUMNS = ("source", "recorded", "current", "judgement")


def _revisions() -> dict[tuple[str, str], str]:
    """``(source, hash a manifest recorded) -> hash the file carries now``, from the ledger.

    Keyed on the *recorded* hash rather than on the source alone, so one source may be judged
    more than once as different studies are regenerated at different times.  The shared
    ``drtmle`` Dockerfile used to be the worked example: two studies shared it and recorded
    different hashes of it.  Regenerating the second one closed that split, and its ledger row
    was deleted at commit ``99d238c``, so all three sharers now record one hash.  The key is
    still the pair, because the next shared source to be regenerated one study at a time will
    split the same way.
    """
    table: dict[tuple[str, str], str] = {}
    for row in pipe_table(REVISIONS, REVISION_COLUMNS):
        key = (row["source"].strip("`"), row["recorded"].strip("`"))
        assert key not in table, f"{key} carries two judgements; a source has one or none"
        assert row["judgement"].startswith("result-neutral:"), (
            f"{key} is declared without saying what kind of claim it makes. A judgement that "
            f"is not 'result-neutral: <reason>' is a regeneration, not a declaration"
        )
        table[key] = row["current"].strip("`")
    return table


DETERMINISM = ROOT / "tests" / "canonical" / "harness_fixture" / "determinism.csv"


def _witness_step(judgement: str) -> str:
    """The determinism step a judgement's last ``Witness:`` names, ``a2`` by default."""
    steps = re.findall(r"Witness: the `([^`]+)` rows", judgement)
    return steps[-1] if steps else "a2"


def test_every_rm39a2_judgement_has_its_determinism_witness() -> None:
    """A result-neutral claim about a stage edit names a run that showed it.

    Each ledger row whose judgement names a ``Witness:`` needs a ``determinism.csv`` row of
    step ``a2`` for the same source, run on the bytes the row calls ``current``, with the
    verdict ``identical``.  Any other a2 verdict for those bytes, from any runner that reads
    them, refutes the claim.  The local thread's ``determinism.py stage`` writes those rows.
    """
    witnesses = pd.read_csv(DETERMINISM, dtype=str, keep_default_na=False)
    if "source_sha256" not in witnesses.columns:
        witnesses = witnesses.assign(source="", source_sha256="")
    # A judgement names its step ("Witness: the `b1` rows"); RM39a2's rows are step a2.
    staged = [row for row in witnesses.itertuples(index=False) if row.step in {"a2", "b1"}]
    witnessed = {
        (row.step, row.source, row.source_sha256) for row in staged if row.verdict == "identical"
    }
    refuted = {
        (row.step, row.source, row.source_sha256) for row in staged if row.verdict != "identical"
    }
    claimed = [
        (_witness_step(row["judgement"]), row["source"].strip("`"), row["current"].strip("`"))
        for row in pipe_table(REVISIONS, REVISION_COLUMNS)
        if "Witness:" in row["judgement"]
    ]
    contradicted = [
        f"{source} at {sha[:12]}" for step, source, sha in claimed if (step, source, sha) in refuted
    ]
    assert contradicted == [], (
        f"a2 rows in {DETERMINISM.name} show these result-neutral sources change a result: "
        f"{contradicted}"
    )
    missing = [
        f"{source} at {sha[:12]} ({step})"
        for step, source, sha in claimed
        if (step, source, sha) not in witnessed
    ]
    assert missing == [], (
        f"{len(missing)} RM39a2 judgements have no identical a2 row in {DETERMINISM.name}; run "
        f"`python -m tests.canonical.harness_fixture.determinism stage`: {missing}"
    )


def test_no_provenance_revision_outlives_the_manifest_it_explains() -> None:
    """The ledger refuses a stale row, on the terms ``accepted_reference_failure`` already sets.

    A declaration explains a difference between one recorded hash and the working tree.  Once
    every study that recorded that hash has been regenerated, there is no difference left and
    the row explains nothing; carried anyway, it would read as a standing exemption for the
    source rather than as a judgement about one edit.
    """
    recorded: dict[str, set[str]] = {}
    for study in STUDIES:
        manifest = json.loads(study.artifact("manifest.json").read_text(encoding="utf-8"))
        for name, digest in manifest["reference_sha256"].items():
            recorded.setdefault(name, set()).add(digest)
    for (name, digest), current in _revisions().items():
        assert digest in recorded.get(name, set()), (
            f"no manifest records {name} at {digest[:12]} any more, so this row explains "
            f"nothing. Remove it rather than carrying a stale exception"
        )
        source = ROOT / name
        assert source.exists(), f"{name} is judged by the ledger but is gone"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == current, (
            f"{name} changed again after it was judged; re-read the edit and restate the "
            f"judgement against the bytes that are committed now"
        )


@pytest.fixture(params=STUDIES, ids=IDS)
def study(request: pytest.FixtureRequest) -> StudyRecord:
    return request.param


@pytest.fixture
def rows(study: StudyRecord) -> pd.DataFrame:
    return _replication_rows(study.slug)


def _recorded_failures(study: StudyRecord) -> pd.DataFrame | None:
    """The study's ``failures.csv``, or ``None`` when no fit failed."""
    path = study.artifact(failures.FAILURES)
    return failures.read(path) if path.exists() else None


def _accounting(study: StudyRecord) -> pd.DataFrame:
    """The study's ``failure-accounting.csv``, empty when no fit failed."""
    path = study.artifact(failures.ACCOUNTING)
    if not path.exists():
        return pd.DataFrame(columns=list(failures.ACCOUNTING_COLUMNS))
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


_STUDY_CACHES: list[Any] = []
_CACHED_STUDY: dict[str, str] = {}


def forget_the_study() -> None:
    """Free the frames of the cached study. ``conftest.py`` calls it after a study's last check."""
    for each in _STUDY_CACHES:
        each.cache_clear()
    _CACHED_STUDY.clear()


def _one_study_at_a_time(function: Any) -> Any:
    """Cache ``function`` per study, and hold the frames of one study at a time.

    ``conftest.py`` keeps a study's tests together on one xdist worker, so the worker meets
    each study in one run of tests. A plain ``functools.cache`` kept every study's frames until
    the worker exited, and a worker grew past 4 GB (more than a 16 GB container holds for 3
    workers). The first call for a new study clears every cache that this decorator wraps.
    """
    cached = functools.cache(function)
    _STUDY_CACHES.append(cached)

    @functools.wraps(function)
    def wrapper(slug: str) -> Any:
        if _CACHED_STUDY.get("slug") != slug:
            forget_the_study()
            _CACHED_STUDY["slug"] = slug
        return cached(slug)

    return wrapper


@_one_study_at_a_time
def _artifacts(slug: str) -> dict[str, pd.DataFrame]:
    """Every committed artifact of a study (:func:`claims.load`), read once per study."""
    return load(STUDY_BY_SLUG[slug])


@_one_study_at_a_time
def _replication_rows(slug: str) -> pd.DataFrame:
    """Load immutable primary rows once per study and worker.

    The frame :func:`_artifacts` read: a second read held a second copy, which on a study of
    millions of rows cost a CI worker gigabytes.
    """
    return _artifacts(slug)["replicates"]


def _verified(study: StudyRecord) -> frozenset[tuple[str, str]] | None:
    """The cells the fast tier recomputes, or ``None`` for every cell (:mod:`verification`)."""
    if verification.budget_of(study) is None:
        return None
    return verification.verified_cells(study)


def _verified_part(study: StudyRecord, frame: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``frame`` on the cells the fast tier recomputes."""
    cells = _verified(study)
    return frame if cells is None else verification.within(frame, cells)


#: A row file with more rows than this is rewritten one column at a time, whatever its size
#: on disk, so that the rewrite stays under the memory gate of ``tests/memory_budget.py``.
COLUMN_WISE_ROWS = 1_000_000


#: Why a check that reads a study's per-draw property rows skips a moments record
#: (``record_kind="moments"``, X54 (l) plan 5.7): it commits no such rows, and
#: ``tests/unit/test_few_cluster_point_estimands_record.py`` recomputes its verdicts, floors,
#: audit block and failure accounting from the moments it commits.
MOMENTS_RECORD = "a moments record commits no per-draw property rows; its record test reads it"


def _skip_a_moments_record(study: StudyRecord) -> None:
    if study.record_kind == "moments":
        pytest.skip(MOMENTS_RECORD)


@_one_study_at_a_time
def _property_rows(slug: str) -> pd.DataFrame:
    """Load immutable property rows once per study and worker, as :func:`_artifacts` read them.

    A study with a verification budget is read on its verified cells alone.
    """
    study = STUDY_BY_SLUG[slug]
    _skip_a_moments_record(study)
    cells = _verified(study)
    if cells is None:
        return _artifacts(slug)["property_replicates"]
    return verification.read_cells(study.artifact("property-replicates.parquet"), cells)


def _property_columns(study: StudyRecord, columns: tuple[str, ...]) -> pd.DataFrame:
    """Some columns of the study's property rows, read alone.

    The rows of a study of tens of millions take gigabytes whole, and a check of the keys,
    the replicate ids or the truths reads a few columns of them.
    """
    _skip_a_moments_record(study)
    return read_row_columns(study.artifact("property-replicates.parquet"), columns)


def _property_records(study: StudyRecord) -> pd.DataFrame | None:
    """The study's ``property-failures.csv``, or ``None`` when no property fit failed."""
    return property_failures.read(study.artifact(property_failures.PROPERTY_FAILURES))


def _property_accounting(study: StudyRecord) -> pd.DataFrame:
    """The study's ``property-failure-accounting.csv``, empty when no property fit failed."""
    path = study.artifact(property_failures.PROPERTY_ACCOUNTING)
    if not path.exists():
        return pd.DataFrame(columns=list(property_failures.PROPERTY_ACCOUNTING_COLUMNS))
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _worst_case_only(study: StudyRecord) -> set[tuple[str, str]]:
    """The ``(property, cell)`` pairs whose accounting reads ``worst case fails``.

    Such a cell passes on the complete case and fails only because the filled values of its
    lost replicates can move a clause out of its band.  The published ``passed`` of the cell is
    False, and the complete-case summary of the module reads True.
    """
    accounting = _property_accounting(study)
    reasons = accounting.loc[accounting["reason"] == failures.WORST_CASE_FAILS]
    return set(zip(reasons["property"], reasons["cell"], strict=True))


@_one_study_at_a_time
def _complete_case_summary(slug: str) -> pd.DataFrame:
    """The study's own property verdicts on the committed rows, before any accounting."""
    study = STUDY_BY_SLUG[slug]
    return study.properties().summarize_properties(_property_rows(slug))


@_one_study_at_a_time
def _property_summary(slug: str) -> pd.DataFrame:
    """Recompute an immutable property summary once per study and worker.

    The study's complete-case verdicts, corrected by the committed property failure
    accounting, which a separate test recomputes from the rows and the records.
    """
    study = STUDY_BY_SLUG[slug]
    _skip_a_moments_record(study)
    return property_failures.correct_properties(
        _complete_case_summary(slug),
        _verified_part(study, _property_accounting(study)),
        module=study.properties(),
    )


def property_bound_consistent(
    configuration: dict[str, Any], bound: float, *, failures_recorded: bool
) -> bool:
    """Whether a manifest's ``property_failure_bound`` obeys rev 3 section 6.

    Parameters
    ----------
    configuration : dict
        The manifest's ``configuration``.
    bound : float
        The module's ``FAILURE_BOUND``.
    failures_recorded : bool
        Whether the study commits ``property-failures.csv``.

    Returns
    -------
    bool
        ``True`` when a stated key equals ``bound`` and the key is stated wherever failure
        records are committed.
    """
    if "property_failure_bound" in configuration:
        return float(configuration["property_failure_bound"]) == bound
    return not failures_recorded


def _cheap(study: StudyRecord) -> StudyRecord:
    """The record at the control budget, with its paired verdict computed.

    A descriptive record publishes no ``passed`` column.  The mutation controls ask whether
    the comparison *could* see a regression, so they read the gated form of its legs.
    """
    margins = dataclasses.replace(study.margins, bootstrap_replicates=CONTROL_BOOTSTRAP)
    return dataclasses.replace(study, margins=margins, paired_role="gated")


class TestArtifacts:
    def test_targeted_composites_attribute_carried_and_replaced_evidence(
        self, study: StudyRecord
    ) -> None:
        """A partial run may not overwrite a historical producer with its new source."""
        from tests.studies import continuous_survival_underflow_rerun as underflow_rerun
        from tests.studies import few_cluster_point_estimands
        from tests.studies.evidence import band_rerun, family_regen
        from tests.studies.evidence.seed_repair import (
            PLAN_PATH,
            ROW_FILES,
            carried_rows_findings,
            carried_rows_sha256,
            current_name,
            digest,
            validate_composite_manifest,
        )

        manifest = json.loads(study.artifact("manifest.json").read_bytes())
        if "generation_mode" not in manifest:
            assert "composite" not in manifest, "composite provenance has lost its generation mode"
            if PLAN_PATH.exists():
                planned = json.loads(PLAN_PATH.read_bytes())["studies"].get(study.slug)
                if (
                    planned is not None
                    and manifest["generated_with"] == planned["baseline_generated_with"]
                ):
                    # The plan hashes the baseline's gzip files.  A row file is Parquet now, so
                    # its rows are compared with the baseline rows through their CSV text.
                    published = {
                        name: hash_
                        for name, hash_ in manifest["sha256"].items()
                        if name not in ROW_FILES.values()
                    }
                    assert set(manifest["sha256"]) == {
                        current_name(name) for name in planned["artifact_sha256"]
                    } and published == {
                        name: hash_
                        for name, hash_ in planned["artifact_sha256"].items()
                        if name not in ROW_FILES
                    }, (
                        "changed artifacts still name only their historical producer; composite provenance is required"
                    )
                    assert (
                        carried_rows_findings(study.slug, study.artifacts, ROW_FILES.values()) == []
                    ), "changed rows still name only their historical producer"
            return
        if manifest["generation_mode"] == few_cluster_point_estimands.RATIO_MODE:
            # Its record test holds the inherited rows to their digests.
            assert few_cluster_point_estimands.replacement_findings(manifest) == []
            return
        if manifest["generation_mode"] == family_regen.MODE:
            assert family_regen.validate(study.slug) == []
            return
        if manifest["generation_mode"] == band_rerun.MODE:
            band_plan = band_rerun.PLAN_PATH.read_bytes()
            band_rerun.validate_composite_manifest(manifest, band_plan)
            assert (
                band_rerun.overlay_subject_findings(study.slug, study.artifacts, manifest) == []
            ), "a reference overlay changed the subject's rows"
            rows = read_rows(study.artifact("property-replicates.parquet"))
            assert digest(csv_text(rows)) == manifest["composite"]["composite_property_csv_sha256"]
            moved = json.loads(band_plan)["studies"][study.slug]["moved_cells"]
            assert (
                band_rerun.carried_digest(rows, moved)
                == manifest["composite"]["carried_property_rows_sha256"]
            ), "a band rerun changed a row its band does not determine"
            return
        if manifest["generation_mode"] == underflow_rerun.MODE:
            underflow_plan = underflow_rerun.PLAN_PATH.read_bytes()
            underflow_rerun.validate_composite_manifest(manifest, underflow_plan)
            entry = json.loads(underflow_plan)["studies"][study.slug]
            rows = underflow_rerun.read_row_file(entry["kind"], study.artifact(entry["row_file"]))
            assert (
                underflow_rerun.carried_digest(entry["kind"], rows, entry["keys"])
                == entry["carried_rows_sha256"]
            ), "the underflow rerun changed a row outside its replaced keys"
            if entry["kind"] == "property":
                # The stamped counts are the records' own: none left, every count zero.
                records = property_failures.read(
                    study.artifact(property_failures.PROPERTY_FAILURES)
                )
                stamped = property_failures.stamp(rows, records)
                if records is None:
                    stamped = stamped.assign(failed_replicates=0)
                assert stamped["failed_replicates"].tolist() == rows["failed_replicates"].tolist()
            record = json.loads(underflow_rerun.RECORD_PATH.read_bytes())
            assert (
                digest(underflow_rerun.RECORD_PATH.read_bytes())
                == (json.loads(underflow_plan)["record"]["sha256"])
            ), "the rerun record changed after the plan"
            for cell, replicate, refit in underflow_rerun.replacements(record, study.slug):
                mine = rows.loc[underflow_rerun.key_mask(entry["kind"], rows, [(cell, replicate)])]
                order = ["cell"] if entry["kind"] == "property" else ["estimand"]
                expected = refit.loc[:, list(mine.columns)].sort_values(order, ignore_index=True)
                mine = mine.sort_values(order, ignore_index=True).astype(expected.dtypes)
                # A refit's rows enter as the record holds them, every column, bit for bit.
                assert csv_text(mine) == csv_text(expected), (
                    f"{cell}/{replicate}: the installed rows are not the recorded refit"
                )
            return
        plan_raw = PLAN_PATH.read_bytes()
        validate_composite_manifest(manifest, plan_raw)
        raw = csv_text(read_rows(study.artifact("property-replicates.parquet")))
        assert digest(raw) == manifest["composite"]["composite_property_csv_sha256"]
        assert carried_rows_findings(study.slug, study.artifacts, ["replicates.parquet"]) == []
        positions = json.loads(plan_raw)["changes"][study.slug]
        assert (
            carried_rows_sha256(raw, positions)
            == manifest["composite"]["carried_property_rows_sha256"]
        )

    def test_the_manifest_and_the_rows_agree_with_the_comparator_state(
        self, study: StudyRecord
    ) -> None:
        """A pending comparator is asserted, never skipped: no reference row and no paired row."""
        manifest = json.loads(study.artifact("manifest.json").read_text(encoding="utf-8"))
        rows = read_rows(study.artifact("replicates.parquet"), columns=["implementation"])
        paired = pd.read_csv(study.artifact("equivalence.csv"))
        found = comparator_findings(
            study, manifest, rows["implementation"].astype(str).unique(), len(paired)
        )
        assert found == [], f"{study.slug}: {found}"

    def test_the_row_files_are_parquet_and_the_writer_reproduces_them(
        self, study: StudyRecord, tmp_path: Path
    ) -> None:
        """Each row file is Parquet, and its CSV text writes back the same table.

        The footer of a Parquet file names the ``pyarrow`` version that wrote it, so the test
        compares the decoded table, its schema and its codec and not the bytes.  The manifest
        hash fixes the bytes of the committed file.
        """
        # A moments record's own files are written by its module, not by ``write_rows``.
        names = ["replicates.parquet"]
        if study.record_kind == "replicates":
            names.append("property-replicates.parquet")
        witnesses = study.artifact(property_failures.PROPERTY_WITNESSES)
        if witnesses.exists():
            names.append(witnesses.name)
        # A row file in parts is checked part by part, each in its compact form.
        files = [
            (part.name, part, study.artifact(name), len(row_parts(study.artifact(name))) > 1)
            for name in names
            for part in row_parts(study.artifact(name))
        ]
        for name, path, whole, in_parts in files:
            assert path.read_bytes()[:4] == b"PAR1", f"{name} is not Parquet"
            schema = pq.read_schema(path)
            assert schema.metadata is None, f"{name} carries pandas schema metadata"
            groups = pq.read_metadata(path)
            codecs = {
                groups.row_group(group).column(index).compression
                for group in range(groups.num_row_groups)
                for index in range(len(schema))
            }
            assert codecs <= {"ZSTD"}, f"{name} uses {codecs}"
            dtype = property_failures.WITNESS_DTYPE if witnesses.name == name else None
            large = path.stat().st_size > COMPACT_BYTES or groups.num_rows > COLUMN_WISE_ROWS
            if in_parts or large:
                # A file this large holds millions of rows, and one rewrite holds the frame,
                # its CSV text and the table at once, several gigabytes. The CSV reader infers
                # each column alone, so the rewrite of one column at a time decodes to the same
                # table column by column. A file that compresses well is large by its row
                # count: the 3.2 million rows of few-cluster-arm-means-cross-fitted-ltmle take
                # 51 MB on disk and raised a worker by 3.5 GB when rewritten whole, and the 1.7
                # million of few-cluster-floor-stacked, 27 MB, also tripped the gate's 1.5 GB.
                for field in schema:
                    column = read_rows(path, columns=[field.name])
                    kept = (
                        None
                        if dtype is None
                        else {key: value for key, value in dtype.items() if key == field.name}
                    )
                    values = column[field.name]
                    if in_parts and values.isna().all():
                        # The writer infers a column's type from the text of the whole row
                        # file, so a part in which the column is empty takes its type from
                        # the other parts, and its own text names none.
                        column = read_rows(whole, columns=[field.name])
                    rows = pd.read_csv(
                        io.BytesIO(csv_text(column)), float_precision="round_trip", dtype=kept
                    )
                    again = pa.Table.from_pandas(rows, preserve_index=False)
                    assert again.schema.field(field.name).equals(field), (name, field.name)
                    stored = pq.read_table(path, columns=[field.name]).column(0)
                    if len(rows) != len(values):
                        assert stored.null_count == len(stored), (name, field.name)
                        continue
                    assert again.column(0).equals(stored), (name, field.name)
                continue
            committed = pq.read_table(path)
            rewritten = tmp_path / name
            write_rows(read_rows(path), rewritten, dtype=dtype)
            assert pq.read_table(rewritten).equals(committed, check_metadata=True), name
            assert pq.read_table(rewritten).schema.equals(committed.schema, check_metadata=True)

    def test_the_manifest_hashes_every_published_result(self, study: StudyRecord) -> None:
        manifest = json.loads(study.artifact("manifest.json").read_text(encoding="utf-8"))
        # A row file published in parts is hashed part by part.
        assert set(manifest["sha256"]) == {
            part.name
            for name in ("replicates.parquet", *property_record_files(study))
            for part in row_parts(study.artifact(name))
        } | {
            "summary.csv",
            "equivalence.csv",
            "performance-tests.csv",
            "properties.csv",
        } | set(study.extra_artifacts) | set(study.property_artifacts) | (
            # A compared study that declares exact parity gates publishes their tables (X59).
            {"parity.csv", "parity-replicates.csv"}
            if study.reference is not None and getattr(study.runner(), "PARITY", None) is not None
            else set()
        ) | {
            # The failure files exist only when a fit failed, and then each is hashed.
            name
            for name in (
                failures.FAILURES,
                failures.ACCOUNTING,
                property_failures.PROPERTY_FAILURES,
                property_failures.PROPERTY_ACCOUNTING,
                property_failures.PROPERTY_WITNESSES,
            )
            if study.artifact(name).exists()
        }
        for name, digest in manifest["sha256"].items():
            assert hashlib.sha256(study.artifact(name).read_bytes()).hexdigest() == digest
        # Reference sources are keyed from the repository root rather than from the study
        # directory, because two studies may share one Docker context and one adapter.
        for name, digest in manifest["reference_sha256"].items():
            source = ROOT / name
            assert source.exists(), f"{name} is hashed by the manifest but is gone"
            current = hashlib.sha256(source.read_bytes()).hexdigest()
            if current == digest:
                continue
            # A moved reference source is one of two things, and the gate has to make the
            # maintainer say which.  A result-determining edit means the artefacts are stale
            # and the study is regenerated.  A result-neutral edit is declared in the ledger.
            # Editing `digest` in the manifest is the third option, and it is the one that
            # leaves the manifest claiming that bytes which never ran produced the result.
            declared = _revisions().get((name, digest))
            assert declared is not None, (
                f"{name} no longer hashes to what {study.slug} recorded. Regenerate the study, "
                f"or record the judgement in {REVISIONS.name} rather than editing the manifest"
            )
            assert declared == current, (
                f"{name} changed again after its judgement in {REVISIONS.name}, which explains "
                f"{declared[:12]} and not {current[:12]}"
            )
        configuration = manifest["configuration"]
        assert configuration["replicates"] == study.replicates
        assert configuration["n"] == study.n
        assert configuration["seed"] == study.seed
        assert configuration["publication_policy"] == study.publication_policy
        assert configuration["margins"] == study.margins.as_json()
        if study.accepted_reference_failure:
            assert configuration["accepted_reference_failure"] == study.accepted_reference_failure
        else:
            assert "accepted_reference_failure" not in configuration
        if study.reference_scenarios:
            assert configuration["reference_scenarios"] == {
                name: list(names) for name, names in study.reference_scenarios.items()
            }
        else:
            assert "reference_scenarios" not in configuration
        recorded = _recorded_failures(study)
        # RM39b2: a stated primary bound equals the record's.  A manifest without it ran under
        # bound 0, which is consistent only when that run recorded no failure.
        assert failures.bound_consistent(
            configuration, study, failures_recorded=recorded is not None
        )
        assert (recorded is None) == (not study.artifact(failures.ACCOUNTING).exists())
        # Rev 3 section 6 (M1): a stated key equals the module's bound, and committed property
        # failure records need the key.  A manifest without either is a run that lost nothing,
        # written before the key existed or carried by ``--skip-properties``.
        assert property_bound_consistent(
            configuration,
            float(study.properties().FAILURE_BOUND),
            failures_recorded=study.artifact(property_failures.PROPERTY_FAILURES).exists(),
        )

    def test_the_subject_side_is_identified_rather_than_described(self, study: StudyRecord) -> None:
        """``"working tree"`` names no run; a version and a revision name one.

        The manifest is not asserted equal to the working tree -- re-execution is what keeps
        the artefacts honest, and a hash gate here would only mean rewriting the manifest for
        a comment change.  What it must do is identify the run well enough to reproduce it.
        """
        manifest = json.loads(study.artifact("manifest.json").read_text(encoding="utf-8"))
        subject = manifest["generated_with"]["subject"]
        assert subject["implementation"] == study.implementation
        assert re.fullmatch(r"\d+\.\d+.*", subject["cleverly_version"]), subject
        assert re.fullmatch(r"[0-9a-f]{40}", subject["cleverly_commit"]), subject
        for package in ("python", "numpy", "scipy", "pandas", "scikit_learn"):
            assert subject[package], f"{package} version missing from the manifest"
        assert set(manifest["study_module_sha256"]) == set(study.modules)
        for module in study.modules:
            assert (ROOT / module).exists(), f"{module} is named by the manifest but is gone"

    def test_the_replication_file_satisfies_the_shared_contract(
        self, study: StudyRecord, rows: pd.DataFrame
    ) -> None:
        validate_replicates(rows, record=study, failures=_recorded_failures(study))

    def test_the_failure_accounting_is_recomputed_from_the_rows_and_records(
        self, study: StudyRecord, rows: pd.DataFrame
    ) -> None:
        recorded = _recorded_failures(study)
        if recorded is None:
            return
        published = _accounting(study)
        recomputed = pd.concat(
            [
                failures.truth_accounting(rows, recorded, record=study),
                failures.paired_accounting(rows, recorded, record=study),
            ],
            ignore_index=True,
        )
        # The hooks read the committed extra artifacts only, so their rows recompute too.
        extra_frames = {name: pd.read_csv(study.artifact(name)) for name in study.extra_artifacts}
        hooks = failures.hook_accounting(study.runner(), recorded, extra_frames, record=study)
        pd.testing.assert_frame_equal(
            published.loc[published["table"] == "hook"].reset_index(drop=True),
            hooks.astype(published.dtypes.to_dict(), errors="ignore"),
            check_exact=False,
            check_dtype=False,
            rtol=1e-12,
            atol=1e-12,
        )
        tables = published.loc[published["table"] != "hook"].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            tables.loc[:, list(recomputed.columns)],
            recomputed.astype(tables.dtypes.to_dict(), errors="ignore"),
            check_exact=False,
            check_dtype=False,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_published_summaries_are_recomputed_from_the_replication_rows(
        self, study: StudyRecord, rows: pd.DataFrame
    ) -> None:
        published = pd.read_csv(study.artifact("summary.csv"))
        pd.testing.assert_frame_equal(
            published,
            summarize(rows, truth_varies=study.truth_varies_by_replicate),
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )

    @pytest.mark.parametrize("name", ["summary", "equivalence", "performance", "properties"])
    def test_reader_facing_tables_are_not_empty(self, study: StudyRecord, name: str) -> None:
        if name == "equivalence" and study.reference is None:
            assert _artifacts(study.slug)[name].empty
            return
        # A study that declares no property cell is a reporting study, not a validation row
        # (``method-benchmarking.md``, "Adding a method row"), and its properties table is empty.
        if name == "properties" and not study.property_cells:
            assert _artifacts(study.slug)[name].empty
            return
        assert not _artifacts(study.slug)[name].empty


def _check_repeat_stability(study: StudyRecord, stability: pd.DataFrame) -> None:
    """The ``repeat_stability`` rows of each label read their own rule (X79).

    A label holds three rows.  ``three_repeats`` and its base arm ``one_repeat`` are positive
    rows that publish the one ratio ``SD(three_repeats) / SD(one_repeat)`` and pass when its upper
    endpoint is below the boundary.  ``second_draw_control`` is the control: it publishes its own
    ratio ``SD(second_draw_control) / SD(one_repeat)`` and passes when its upper endpoint is at or
    above the boundary.  Where a study declares a spread floor, every row also needs the one-draw
    share above it.  The three rows share ``property_passed``, the positive and control verdicts
    together.
    """
    module = study.properties()
    bound = module.MAX_REPEAT_SPREAD_RATIO
    floor = getattr(module, "STABILITY_SPREAD_FLOOR", None)
    cells = stability["cell"].astype(str)
    labels = cells.map(lambda cell: cell.rpartition("__")[0])
    arms = cells.map(lambda cell: cell.rpartition("__")[2])
    assert set(arms) == {"three_repeats", "one_repeat", "second_draw_control"}
    for label in sorted(set(labels)):
        group = stability.loc[labels == label].set_index(arms[labels == label])
        assert len(group) == 3, label
        assert group.loc["three_repeats", "role"] == "positive"
        assert group.loc["one_repeat", "role"] == "positive"
        assert group.loc["second_draw_control", "role"] == "control"
        positive, control = group.loc["three_repeats"], group.loc["second_draw_control"]
        for column in ("spread_ratio", "spread_ratio_ci_lower", "spread_ratio_ci_upper"):
            # The base arm shares the pair's interval; the control reads an interval of its own.
            assert group.loc["one_repeat", column] == positive[column], (label, column)
        assert control["spread_ratio_ci_upper"] != positive["spread_ratio_ci_upper"], label
        assert control["spread_ratio_boundary"] == positive["spread_ratio_boundary"] == bound
        above_floor = True
        if floor is not None and "one_draw_spread_share" in group:
            share = group["one_draw_spread_share"]
            assert share.nunique() == 1, label
            above_floor = bool(share.iloc[0] > floor)
        positive_ok = bool(positive["spread_ratio_ci_upper"] < bound) and above_floor
        control_ok = bool(control["spread_ratio_ci_upper"] >= bound) and above_floor
        for arm in ("three_repeats", "one_repeat"):
            assert bool(group.loc[arm, "passed"]) is positive_ok, (label, arm)
        assert bool(control["passed"]) is control_ok, label
        assert group["property_passed"].nunique() == 1, label
        assert bool(group["property_passed"].iloc[0]) is (positive_ok and control_ok), label


def _check_diagnostic_repeat_stability(stability: pd.DataFrame) -> None:
    """A diagnostic ``repeat_stability`` family: two arms per key, one shared ratio, no verdict.

    The five-draw arm and the one-draw arm of a key publish the paired spread ratio
    ``SD(five_draws) / SD(one_draw)`` across fold seeds on one fixed sample, with its interval.
    Each row passes, because a diagnostic states no verdict.
    """
    cells = stability["cell"].astype(str)
    labels = cells.map(lambda cell: cell.rpartition("__")[0])
    arms = cells.map(lambda cell: cell.rpartition("__")[2])
    assert set(arms) == {"five_draws", "one_draw"}
    assert set(stability["role"]) == {property_verdicts.DIAGNOSTIC_ROLE}
    assert stability["passed"].astype(bool).all()
    for label in sorted(set(labels)):
        group = stability.loc[labels == label].set_index(arms[labels == label])
        assert len(group) == 2, label
        for column in ("spread_ratio", "spread_ratio_ci_lower", "spread_ratio_ci_upper"):
            assert group.loc["five_draws", column] == group.loc["one_draw", column], (label, column)
        low, ratio, high = (
            float(group.loc["five_draws", column])
            for column in ("spread_ratio_ci_lower", "spread_ratio", "spread_ratio_ci_upper")
        )
        assert low <= ratio <= high, label
        five, one = (float(group.loc[arm, "empirical_se"]) for arm in ("five_draws", "one_draw"))
        assert math.isclose(ratio, five / one, rel_tol=1e-9), label


def _stability_study(floor: float | None = 1e-8) -> Any:
    module = SimpleNamespace(MAX_REPEAT_SPREAD_RATIO=1.0)
    if floor is not None:
        module.STABILITY_SPREAD_FLOOR = floor
    return SimpleNamespace(properties=lambda: module)


def _stability_published(
    *,
    positive: float = 0.7,
    control: float = 1.1,
    passed: tuple[bool, bool, bool] = (True, True, True),
    joint: bool = True,
    share: float | None = 0.3,
) -> pd.DataFrame:
    """One label's three published stability rows; each arm's upper endpoint is its own."""
    records = []
    for arm, role, upper, ok in zip(
        ("three_repeats", "one_repeat", "second_draw_control"),
        ("positive", "positive", "control"),
        (positive, positive, control),
        passed,
        strict=True,
    ):
        records.append(
            {
                "cell": f"label__{arm}",
                "role": role,
                "spread_ratio": upper - 0.1,
                "spread_ratio_ci_lower": upper - 0.2,
                "spread_ratio_ci_upper": upper,
                "spread_ratio_boundary": 1.0,
                "passed": ok,
                "property_passed": joint,
                **({} if share is None else {"one_draw_spread_share": share}),
            }
        )
    return pd.DataFrame(records)


class TestRepeatStabilityReading:
    """X79: the control reads its own ratio and can fail without the positive failing."""

    def test_a_label_that_reads_its_own_rules_is_accepted(self) -> None:
        _check_repeat_stability(_stability_study(), _stability_published())
        _check_repeat_stability(_stability_study(None), _stability_published(share=None))

    def test_a_control_below_the_boundary_must_be_red_and_the_label_with_it(self) -> None:
        red = _stability_published(control=0.5, passed=(True, True, False), joint=False)
        _check_repeat_stability(_stability_study(), red)
        green = _stability_published(control=0.5)
        with pytest.raises(AssertionError):
            _check_repeat_stability(_stability_study(), green)
        with pytest.raises(AssertionError):
            _check_repeat_stability(
                _stability_study(), _stability_published(control=0.5, passed=(True, True, False))
            )

    def test_the_control_may_not_publish_the_positive_s_interval(self) -> None:
        """The defect X79 fixes: the old control wrote the pair's interval and verdict."""
        old = _stability_published(control=0.7)
        with pytest.raises(AssertionError):
            _check_repeat_stability(_stability_study(), old)

    def test_a_positive_at_the_boundary_is_red(self) -> None:
        """The deliberate mutation of the repeat layer: a median equal to draw 0 reads U = 1."""
        mutant = _stability_published(positive=1.0, passed=(False, False, True), joint=False)
        _check_repeat_stability(_stability_study(), mutant)
        with pytest.raises(AssertionError):
            _check_repeat_stability(_stability_study(), _stability_published(positive=1.0))

    def test_a_share_below_the_floor_turns_every_row_red(self) -> None:
        rounding = _stability_published(share=1e-12, passed=(False, False, False), joint=False)
        _check_repeat_stability(_stability_study(), rounding)
        with pytest.raises(AssertionError):
            _check_repeat_stability(_stability_study(), _stability_published(share=1e-12))


def _learned_regimen_verdict(row: Any) -> bool:
    """The verdict of ``learned-regimen-fold-covariance`` (X335) from the row's published values.

    Coverage, SE ratio, bias and counts are on the row. The 99% bias interval follows from the
    standardized bias and the number of intervals.
    """
    if row.withheld + row.refused > 0.02 * row.attempts or row.intervals < 2:
        return False
    if row.shown_fallbacks > 0.02 * row.intervals:
        return False
    coverage = (row.coverage_ci_lower, row.coverage_ci_upper)
    ratio = (row.se_ratio_ci_lower, row.se_ratio_ci_upper)
    if row.property == "primary":
        half = stats.t.ppf(0.995, row.intervals - 1) / math.sqrt(row.intervals)
        unbiased = abs(row.bias) + half < 0.25
        return bool(unbiased and coverage[0] >= 0.90 and ratio[0] >= 0.80 and ratio[1] <= 1.20)
    if row.property == "controls":
        return bool({"N1": coverage[1] < 0.92, "N2": ratio[0] > 1.07}[row.cell])
    passed = coverage[0] >= 0.92
    if row.property == "calibration":
        passed = passed and coverage[1] <= 0.98
    if row.cell != "U8":
        passed = passed and ratio[0] >= 0.93 and ratio[1] <= 1.07
    return bool(passed)


def test_the_learned_regimen_verdict_reads_the_bias_interval() -> None:
    """A standardized bias of 0.20 lies inside the margin, and its interval does not."""
    table = pd.read_csv(
        ROOT / "tests" / "canonical" / "learned_regimen_fold_covariance" / "properties.csv"
    )
    primary = table.loc[table["property"] == "primary"].iloc[0]
    assert _learned_regimen_verdict(primary)
    assert not _learned_regimen_verdict(primary.replace(primary["bias"], 0.20))
    assert not _learned_regimen_verdict(primary.replace(primary["intervals"], 1))


class TestPublishedVerdicts:
    """The deterministic half of the published verdicts, recomputed from the rows."""

    def test_the_riesz_floor_and_separation_rows_read_their_own_endpoints(
        self, study: StudyRecord
    ) -> None:
        """R1: each ``coverage_floor`` and ``paired_separation`` row's verdict is its own.

        A floor row passes when its exact 99% coverage lower bound clears the declared floor.
        A separation positive passes when its absolute-bias upper bound falls below the pair's
        threshold ``tau``, and its control (the detection check) when its lower bound exceeds
        half the exact limit.
        """
        families = {"coverage_floor", "paired_separation"}
        if not families & set(study.property_cells):
            pytest.skip("study declares no coverage-floor or paired-separation cell")
        published = property_verdicts.read_property_table(study)
        for row in published.loc[published["property"].isin(families)].itertuples():
            if row.property == "coverage_floor":
                expected = row.coverage_ci_lower >= study.margins.coverage_floor
            elif row.role == "control":
                expected = row.raw_bias_lower > row.limit / 2
            else:
                expected = row.raw_bias_upper < row.tau
            assert bool(row.passed) is bool(expected), (
                f"{row.property}/{row.cell} publishes passed={row.passed} against its own endpoints"
            )

    def test_the_riesz_representer_level_rows_read_their_own_endpoints(
        self, study: StudyRecord
    ) -> None:
        """R1 ``riesz-direct``: each ``representer_level`` row's verdict is its own.

        The statistic is the mean relative representer error plus ``2.576 sd / sqrt(R)``. A
        positive passes when it falls below the declared threshold, and the additive-dictionary
        control when it reaches the threshold.
        """
        published = property_verdicts.read_property_table(study)
        level = published.loc[published["property"] == "representer_level"]
        if level.empty:
            pytest.skip("study publishes no representer-level row")
        from tests.studies.riesz_direct import LEVEL_THRESHOLD

        for row in level.itertuples():
            below = row.upper < LEVEL_THRESHOLD
            expected = below if row.role == "positive" else not below
            assert bool(row.passed) is bool(expected), (
                f"representer_level/{row.cell} publishes passed={row.passed} against its own "
                "statistic"
            )

    def test_the_bias_and_coverage_intervals_are_the_rows_own(
        self, study: StudyRecord, rows: pd.DataFrame
    ) -> None:
        published = pd.read_csv(study.artifact("performance-tests.csv")).set_index(
            ["implementation", "scenario", "estimand"]
        )
        for key, group in rows.groupby(["implementation", "scenario", "estimand"], sort=True):
            record = published.loc[key]
            inference = group["inference_estimate"].to_numpy(dtype=float)
            truth = (
                group["truth"].to_numpy(dtype=float)
                if study.truth_varies_by_replicate
                else truth_on_inference_scale(
                    str(key[2]),
                    float(group["truth"].iloc[0]),
                    str(group["inference_scale"].iloc[0]),
                )
            )
            bias = student_interval(
                inference - truth, confidence_level=study.margins.confidence_level
            )
            coverage = clopper_pearson(
                int(group["covered"].sum()),
                len(group),
                confidence_level=study.margins.confidence_level,
            )
            assert bias.low == pytest.approx(record["bias_ci_lower"], rel=1e-12)
            assert bias.high == pytest.approx(record["bias_ci_upper"], rel=1e-12)
            assert coverage.low == pytest.approx(record["coverage_ci_lower"], rel=1e-12)
            assert coverage.high == pytest.approx(record["coverage_ci_upper"], rel=1e-12)

    def test_every_verdict_is_the_consequence_of_its_recorded_endpoints(
        self, study: StudyRecord
    ) -> None:
        """No verdict column may say something its own interval does not."""
        published = pd.read_csv(study.artifact("performance-tests.csv"))
        expected_bias = (published["bias_ci_lower"] >= -published["bias_margin"]) & (
            published["bias_ci_upper"] <= published["bias_margin"]
        )
        assert published["bias_equivalent"].equals(expected_bias)
        assert published["coverage_valid"].equals(
            published["coverage_ci_lower"] >= published["coverage_floor"]
        )
        assert published["se_calibrated"].equals(
            (published["se_ratio_ci_lower"] >= published["se_ratio_margin_lower"])
            & (published["se_ratio_ci_upper"] <= published["se_ratio_margin_upper"])
        )
        gates = failures.cell_gates(_accounting(study), "performance")
        accounted = pd.Series(
            [
                gates.get((str(i), str(s), str(e)), (True, ""))[0]
                for i, s, e in published[["implementation", "scenario", "estimand"]].itertuples(
                    index=False
                )
            ],
            index=published.index,
        )
        point_only = (
            published["point_only"].astype(bool)
            if "point_only" in published
            else pd.Series(False, index=published.index)
        )
        assert set(published.loc[point_only, "scenario"]) <= set(study.point_only_scenarios)
        reported = (
            published["reported"].astype(bool)
            if "reported" in published
            else pd.Series(False, index=published.index)
        )
        assert set(published.loc[reported, "scenario"]) <= set(study.reported_scenarios)
        assert published["passed"].equals(
            (
                reported
                | (
                    published["bias_equivalent"]
                    & (point_only | (published["coverage_valid"] & published["se_calibrated"]))
                )
            )
            & accounted
        )

    def test_each_implementation_independently_performs_against_truth(
        self, study: StudyRecord
    ) -> None:
        published = pd.read_csv(study.artifact("performance-tests.csv"))
        assert set(published["implementation"]) == set(study.implementations)
        assert (published["confidence_level"] == study.margins.confidence_level).all()
        if study.publication_policy == "gated":
            failures = published.loc[~published["passed"]]
            if study.accepted_reference_failure:
                failures = failures.loc[failures["implementation"] != study.reference]
            # The named exceptions: rows of ``ACCEPTED_BY_EXCEPTION``, each keyed to its study,
            # implementation, scenario and estimand.  Any other failed row still fails here.
            accepted = [
                key.key
                for key in ACCEPTED_BY_EXCEPTION
                if key.slug == study.slug and key.kind == "truth"
            ]
            if not failures.empty:
                named = failures[["implementation", "scenario", "estimand"]].agg("/".join, axis=1)
                failures = failures.loc[~named.isin(accepted)]
            assert failures.empty, failures.to_string()

    def test_the_subject_is_similar_to_and_no_worse_than_the_reference(
        self, study: StudyRecord
    ) -> None:
        if study.reference is None:
            pytest.skip("study declares no comparison implementation")
        published = pd.read_csv(study.artifact("equivalence.csv"))
        # Only a recorded failure may leave a replication out of the pairing.
        failed = failures.expand(_recorded_failures(study), study)
        lost = failed.groupby(["scenario", "estimand"])["replicate"].nunique()
        assert [
            int(lost.get((str(s), str(e)), 0))
            for s, e in published[["scenario", "estimand"]].itertuples(index=False)
        ] == published["dropped_replications"].astype(int).tolist()
        if study.paired_role == "descriptive":
            # The endpoints stay; the verdict does not.  No accounting row corrects it.
            assert "passed" not in published.columns
            assert set(published["comparison_conclusion"]) == {"descriptive"}
            return
        gates = failures.cell_gates(_accounting(study), "equivalence")
        equivalent = published["paired_similarity"] & published["subject_not_inferior"]
        own = np.select(
            [
                published["coverage_superior"],
                equivalent,
                # A cell whose calibration bound is wider than the calibration margin could
                # not have concluded non-inferiority at any true excess, so its failure is a
                # statement about the design and is named apart from an unsettled one.
                ~published["calibration_resolved"],
            ],
            ["superior", "equivalent", "underpowered"],
            default="inconclusive",
        )
        expected = [
            failures.accounted_conclusion(
                str(conclusion),
                equivalent=bool(similar),
                gate=gates.get((str(s), str(e)), (True, failures.WITHIN_BOUND)),
            )
            for conclusion, similar, s, e in zip(
                own, equivalent, published["scenario"], published["estimand"], strict=True
            )
        ]
        assert published["passed"].tolist() == [passed for _, passed in expected], (
            "the published verdict is not an equivalence or superiority conclusion"
        )
        assert published["comparison_conclusion"].tolist() == [c for c, _ in expected]
        assert published["calibration_resolved"].equals(
            ~published["se_comparable"]
            | (
                published["calibration_excess_resolution"]
                <= published["calibration_noninferiority_margin"]
            )
        ), "the resolution flag is not the published width against the published margin"
        if study.publication_policy == "gated":
            assert published["passed"].all(), published.loc[~published["passed"]]

    def test_the_reference_is_reported_on_its_own_terms(self, study: StudyRecord) -> None:
        """A reference that degrades is a reference finding, not a subject failure.

        The subject is required to be valid either way.  The reference is required to be
        valid unless the study declared in advance that it is not, which is the whole content
        of ``accepted_reference_failure``: a comparator can be worth comparing against on
        agreement and non-inferiority while failing its own truth gates, and the alternative
        the framework offered was deleting it.  The declaration is checked against the rows,
        so a study cannot carry a reason for a failure it no longer has.
        """
        if study.reference is None:
            pytest.skip("study declares no comparison implementation")
        published = pd.read_csv(study.artifact("equivalence.csv"))
        if study.publication_policy == "reporting":
            return
        # A subject truth row admitted by a named exception leaves ``subject_valid`` false for its
        # scenario and estimand, and only there.
        accepted = {
            key.key.split("/", 1)[1]
            for key in ACCEPTED_BY_EXCEPTION
            if key.slug == study.slug
            and key.kind == "truth"
            and key.key.split("/", 1)[0] != study.reference
        }
        invalid = published.loc[~published["subject_valid"]]
        named = invalid["scenario"] + "/" + invalid["estimand"]
        assert named.isin(accepted).all(), invalid.loc[~named.isin(accepted)]
        if not study.accepted_reference_failure:
            assert published["reference_valid"].all(), published.loc[~published["reference_valid"]]
            return
        assert not published["reference_valid"].all(), (
            f"{study.slug} declares an accepted reference failure but every reference row "
            f"is valid; the declaration is stale"
        )
        assert published["passed"].all(), (
            "an accepted reference failure must not relax the subject's own paired verdict"
        )

    @pytest.mark.verification
    def test_a_budgeted_gate_table_is_recomputed_whole(self, study: StudyRecord) -> None:
        """Every value, limit and verdict of ``gates.csv``, where the fast tier reads a subset.

        ``GATE_READS`` names the columns the study's gates read, so that the rows are never held
        whole.
        """
        columns = getattr(study.runner(), "GATE_READS", None)
        if verification.budget_of(study) is not None or columns is None:
            pytest.skip("only the every-cell run reads the whole gate table")
        committed = pd.read_csv(study.artifact(study.runner().GATES_FILE))
        table = study.runner().gate_table(_property_columns(study, columns))

        def compare(published: pd.DataFrame) -> None:
            pd.testing.assert_frame_equal(table, published, check_dtype=False, rtol=1e-6)

        compare(committed)
        moved = committed.copy()
        moved.loc[moved.index[-1], "value"] += 1e-3
        with pytest.raises(AssertionError):
            compare(moved)

    @pytest.mark.verification
    def test_paper_property_verdicts_are_recomputed_from_the_replication_rows(
        self, study: StudyRecord
    ) -> None:
        if not study.property_cells:
            pytest.skip("study declares no property cell")
        published = property_verdicts.read_property_table(study)
        budget = verification.budget_of(study)
        joint = list(budget.joint_columns) if budget is not None else []
        pd.testing.assert_frame_equal(
            _verified_part(study, published).drop(columns=joint),
            _property_summary(study.slug).drop(columns=joint),
            check_exact=False,
            check_dtype=False,
            rtol=1e-9,
            atol=1e-9,
        )
        if study.publication_policy == "gated":
            # The named exceptions: property rows of ``ACCEPTED_BY_EXCEPTION`` keyed to this
            # study's property and cell.  Any other failed row still fails here.
            accepted = {
                key.key
                for key in ACCEPTED_BY_EXCEPTION
                if key.slug == study.slug and key.kind == "property"
            }
            named = published["property"] + "/" + published["cell"]
            gated = published.loc[~named.isin(accepted)]
            assert gated["passed"].all(), gated.loc[~gated["passed"]].to_string()
            assert gated["property_passed"].all(), gated.loc[~gated["property_passed"]].to_string()

    def test_the_summary_publishes_every_declared_cell_once(self, study: StudyRecord) -> None:
        """No other check of a verdict sees a declared cell that has no row, or two."""
        if not study.property_cells:
            pytest.skip("the study declares no property cells")
        published = property_verdicts.read_property_table(study)
        cells = list(zip(published["property"], published["cell"], strict=True))
        declared = {
            (family, cell) for family, named in study.property_cells.items() for cell in named
        }
        assert len(cells) == len(set(cells))
        assert declared <= set(cells)
        # Some studies publish reported rows beside the declared cells. The fast tier recomputes a
        # budgeted study on some cells only, so its summary holds the declared ones and no other.
        if study.slug in verification.VERIFICATION_BUDGETS:
            assert declared == set(cells)

    def test_the_exact_bound_flag_agrees_with_the_module_and_the_published_columns(
        self, study: StudyRecord
    ) -> None:
        """Three statements of one fact, which can only disagree by mistake.

        The registry flag says the study claims an efficiency ratio.  The property module
        declares the band that ratio is read against.  The committed table carries the
        populated columns.  A study that says one and not the others has a verdict rule
        nobody reads, which is the state that let a bandless study publish calibration
        verdicts no test checked.
        """
        noise_declared = any(
            cell.endswith("noise_control")
            for cell in study.property_cells.get("interval_calibration", ())
        )
        flagged = bool(noise_declared and study.calibration_efficiency_ratio)
        declared = hasattr(study.properties(), "EFFICIENCY_RATIO_BAND")
        published = pd.read_csv(study.artifact("properties.csv"))
        columns = [name for name in published if name.startswith("efficiency_")]
        populated = bool(columns) and bool(published[columns].notna().any().any())
        # A module may publish the ratio as a reading with no band, which it declares by name;
        # it then claims no ratio and declares no band, and only the columns are populated.
        readings = bool(getattr(study.properties(), "EFFICIENCY_COLUMNS_ARE_READINGS", False))
        assert flagged == declared == (populated and not readings), (
            f"{study.slug} flags an exact efficiency ratio={flagged}, declares a band="
            f"{declared} and publishes populated efficiency columns={populated} "
            f"(as readings={readings})"
        )
        assert not readings or populated, f"{study.slug} declares readings it does not publish"

    def test_no_property_row_publishes_another_row_s_verdict(self, study: StudyRecord) -> None:
        """The gate the performance table had and this one did not.

        ``crossfit_overfitting`` computed one scalar from three statements -- two per-row and
        one paired -- and broadcast it across the property.  So ``in_sample_control``, a
        deliberately in-sample fit with 0.65 coverage and an SE ratio of 0.58, published
        ``passed=True`` beside the *cross-fit* arm's rule.  It was not wrong to pass; its own
        rule is that it must understate its spread, and it does.  Nothing published said so,
        which is the defect: a reader could not tell which claim the verdict answered.

        Every row's ``passed`` must therefore follow from that row's own endpoints, and the
        clause that really is about the pair lives in ``property_passed``.
        """
        if not study.property_cells:
            pytest.skip("study declares no property cell")
        published = property_verdicts.read_property_table(study)
        control = published["role"] == "control"

        def verdicts(mask: pd.Series, column: str) -> list[bool]:
            # ``bias_equivalent`` reads back as object, not bool: the rate rows leave it
            # blank, so the column is mixed and ``Series.equals`` would compare dtypes.
            return [bool(value) for value in published.loc[mask, column]]

        families = set(study.property_cells)
        diagnostic = _diagnostic_families(study.slug)
        unclassified = sorted(
            families
            - BIAS_GATED_PROPERTIES
            - ENDPOINT_GATED_PROPERTIES
            - FOLD_COVARIANCE_PROPERTIES
            - REGRET_PROPERTIES
            - LEARNED_REGIMEN_PROPERTIES
            - GATED_IN_STUDY.get(study.slug, frozenset())
            - diagnostic
        )
        assert unclassified == [], (
            f"{unclassified} declare cells but no per-row rule this test knows how to check. "
            f"A family arriving without one is how a control came to publish the positive "
            f"arm's verdict; classify it above rather than leaving it ungated"
        )

        if "contrast_interval" in families:
            for _, row in published[published["property"] == "contrast_interval"].iterrows():
                checks = []
                for key, (limit, op) in study.properties()._limits(row.cell).items():
                    x = row[key]
                    decision = {"<": x < limit, ">": x > limit, "<=": x <= limit, ">=": x >= limit}[
                        op
                    ]
                    assert row[key + "_passed"] == decision, (row.cell, key)
                    checks.append(decision)
                assert checks and row.passed == all(checks), row.cell

        # A reported family has the opposite failure mode to a gated one, so it gets the
        # opposite check.  A gated row must not publish another row's verdict; a reported
        # row must not publish a verdict at all.  Every cell carries the diagnostic role,
        # which is what the rendered table reads to print "reported" instead of "pass", and
        # every cell publishes the coverage interval the family exists to report.
        for family in sorted(families & diagnostic):
            reported = published.loc[published["property"] == family]
            assert set(reported["role"]) == {property_verdicts.DIAGNOSTIC_ROLE}, (
                f"{family} publishes roles {sorted(set(reported['role']))}; a reported "
                f"family whose rows carry a gated role reads as a claim it does not make"
            )
            assert reported["passed"].all() and reported["property_passed"].all(), (
                f"{family} publishes a failed verdict, and it declares no margin to fail"
            )
            # A fitted-slope row reports its slope interval in place of a coverage interval.
            interval = reported[["coverage_ci_lower", "coverage_ci_upper"]].notna().all(axis=1)
            if {"slope_ci_lower", "slope_ci_upper"} <= set(reported.columns):
                interval |= reported[["slope_ci_lower", "slope_ci_upper"]].notna().all(axis=1)
            assert interval.all(), (
                f"{family} publishes no coverage interval, which is what it reports"
            )
        for family in sorted(families & BIAS_GATED_PROPERTIES):
            rows = published["property"] == family
            assert verdicts(rows & ~control, "passed") == verdicts(
                rows & ~control, "bias_equivalent"
            ), f"{family}: a positive row's verdict is not its own bias-equivalence endpoint"
            assert verdicts(rows & control, "passed") == [
                bool(_with_alternative(row, row.bias_discriminated))
                for row in published.loc[rows & control].itertuples()
            ], f"{family}: a control's verdict is not its own discrimination endpoint"

        # Two clauses, and the second is the one a bias-gated rule cannot state.  Each row
        # keeps its own direction on the bias, and every row of the family must also have
        # reported an error on the scale of its own spread -- otherwise the fit collapsed and
        # the bias beside it is evidence about the collapse, not about the union model.
        low, high = property_verdicts.UNION_MODEL_SE_BAND
        union = published.loc[published["property"].isin(property_verdicts.UNION_MODEL_FAMILIES)]
        for row in union.itertuples():
            if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                # A diagnostic row of a union-model family reports and is never red; a joint
                # clause the study declares reads it (the dose-response targeting gain).
                assert bool(row.passed) and bool(row.property_passed), (
                    f"{row.cell} is a diagnostic row and publishes a verdict"
                )
                continue
            endpoint = (
                _with_alternative(row, row.bias_discriminated)
                if row.role == "control"
                else row.bias_equivalent
            )
            expected = bool(endpoint) and low <= row.se_ratio <= high
            assert bool(row.passed) is expected, (
                f"{row.cell} publishes passed={row.passed} against its own union-model "
                f"endpoints: bias {endpoint}, SE ratio {row.se_ratio}"
            )

        # The split-variance witness of a repeated-split study: an ``indep`` row is a control
        # that passes when its own SE-ratio interval lies wholly below the calibration band, and
        # the ``draw0`` and ``nospread`` rows report and state no verdict.
        witness = published.loc[published["property"] == "split_variance_witness"]
        band_low = study.margins.calibration_se_ratio[0]
        for row in witness.itertuples():
            if str(row.cell).endswith("indep"):
                assert row.role == "control", f"{row.cell} is an indep witness, not a control"
                assert bool(row.passed) is bool(row.se_ratio_ci_upper < band_low), (
                    f"{row.cell} publishes passed={row.passed} against its own SE-ratio upper "
                    f"end {row.se_ratio_ci_upper} and the band's lower limit {band_low}"
                )
            else:
                assert row.role == property_verdicts.DIAGNOSTIC_ROLE, (
                    f"{row.cell} is a descriptive witness and carries a gated role"
                )
                assert bool(row.passed) and bool(row.property_passed), (
                    f"{row.cell} is a diagnostic row and publishes a verdict"
                )

        refuter = published.loc[published["property"].isin({"refuter_size", "refuter_power"})]
        if not refuter.empty:
            declared = study.runner()
            for row in refuter.itertuples():
                count = round(row.rejection_rate * row.replicates)
                expected = (
                    count <= declared.SIZE_MAX_REJECTIONS
                    if row.property == "refuter_size"
                    else count >= declared.POWER_MIN_DETECTIONS
                )
                assert bool(row.passed) is expected, (
                    f"{row.cell} publishes passed={row.passed} against its own count {count}"
                )

        pit = published.loc[published["property"] == "censored_pit"]
        if not pit.empty:
            declared = study.runner()
            for row in pit.itertuples():
                name, reading = str(row.cell).split("__", 1)
                cell = declared.CELLS[name]
                role = declared.READING if reading == "either" else cell.role(reading)
                count = round(row.rejection_rate * row.replicates)
                if role == declared.SIZE:
                    expected = declared.size_passes(count, int(row.replicates))
                elif role == declared.POWER:
                    floor = declared.MUTATION_FLOOR if cell.mutation else declared.POWER_FLOOR
                    expected = declared.power_passes(count, int(row.replicates), floor)
                else:
                    assert row.role == property_verdicts.DIAGNOSTIC_ROLE, row.cell
                    expected = True
                assert bool(row.passed) is expected, (
                    f"{row.cell} publishes passed={row.passed} against its own count {count}"
                )

        local = published.loc[
            published["property"].isin(
                {"censored_pit_local", "path_calibration", "calibration_columns"}
            )
        ]
        if not local.empty:
            declared = study.runner()
            for row in local.itertuples():
                name, reading = str(row.cell).split("__", 1)
                cell = declared.CELLS[name]
                count = round(row.rejection_rate * row.replicates)
                verdict = declared.reading_verdict(cell, reading, count, int(row.replicates))
                # X344 writes an ungated reading of a correct model as positive, so that the
                # failure accounting reads it: too many rejections there are a defect suspect.
                suspect = row.property == "calibration_columns" and declared.suspect(cell, reading)
                if verdict["role"] == declared.READING and not suspect:
                    assert row.role == property_verdicts.DIAGNOSTIC_ROLE, row.cell
                else:
                    assert row.role != property_verdicts.DIAGNOSTIC_ROLE, row.cell
                expected = verdict["verdict"] in {"pass", "reading"}
                assert bool(row.passed) is expected, (
                    f"{row.cell} publishes passed={row.passed} against its own count {count}"
                )

        relative = published.loc[
            published["property"].isin({"refuter_size_relative", "refuter_mutation"})
        ]
        if not relative.empty:
            declared = study.runner()
            margin = declared.RELATIVE_MARGIN
            for row in relative.itertuples():
                inside = -margin < row.relative_ci_lower and row.relative_ci_upper < margin
                if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                    expected = True
                elif row.property == "refuter_size_relative":
                    expected = inside
                else:
                    count = round(row.rejection_rate * row.replicates)
                    outside = row.relative_ci_lower > margin or row.relative_ci_upper < -margin
                    expected = count > declared.SIZE_MAX_REJECTIONS and outside
                assert bool(row.passed) is expected, (
                    f"{row.cell} publishes passed={row.passed} against its own interval "
                    f"{row.relative_ci_lower} to {row.relative_ci_upper}"
                )

        # X76 (a): a positive residual-share or widened-coverage row answers to the lower limit
        # of its exact interval, the plain control to the upper limit, against the study's
        # declared floors and ceiling.
        limits = published.loc[
            published["property"].isin({"residual_witness", "residual_necessity"})
        ]
        if not limits.empty:
            declared = study.runner()
            for row in limits.itertuples():
                if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                    expected = True
                elif row.property == "residual_witness":
                    expected = row.coverage_ci_lower >= declared.WITNESS_SHARE
                elif row.role == "positive":
                    expected = row.coverage_ci_lower >= declared.NECESSITY_FLOOR
                else:
                    expected = row.coverage_ci_upper < declared.NECESSITY_CEILING
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own limit"
                )

        shares = {"label_supported", "inside_limit", "names_width", "early_horizon"}
        width = published.loc[published["property"].isin({"narrow_past_limit", *shares})]
        for row in width.itertuples():
            declared = study.properties()
            if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                expected = True
            elif row.property == "narrow_past_limit":
                expected = row.se_ratio_ci_upper < declared.NARROW_CEILING[row.cell]
            elif row.property in getattr(declared, "EVERY_FIT", ()):
                expected = row.coverage == 1.0 and row.coverage_ci_lower >= declared.SHARE_FLOOR
            elif row.property == "names_width":
                expected = row.coverage_ci_lower >= declared.EVERY_DRAW
            else:
                expected = row.coverage_ci_lower >= declared.SHARE_FLOOR
            assert bool(row.passed) is bool(expected), (
                f"{row.property}/{row.cell} publishes passed={row.passed} against its own endpoint"
            )

        limit_levels = {
            "default_level_coverage",
            "upper_level_coverage",
            "level_control",
            "wide_level_control",
            "moved_logit_control",
        }
        limits = published.loc[published["property"].isin(limit_levels)]
        for row in limits.itertuples():
            declared = study.properties()
            floor, ceiling = declared.DEFAULT_BAND
            if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                expected = True
            elif row.property == "default_level_coverage":
                expected = (
                    row.coverage_ci_lower >= floor
                    and row.coverage_ci_upper <= ceiling
                    and row.refusal_rate_ci_upper < getattr(row, declared.REFUSAL_LIMIT)
                    and row.in_scope_share_ci_lower >= declared.IN_SCOPE_FLOOR
                    and row.level_gain_ci_lower > 0.0
                )
            elif row.property == "upper_level_coverage":
                expected = row.coverage_ci_lower >= declared.UPPER_FLOOR
            elif row.property in ("level_control", "moved_logit_control"):
                expected = row.coverage_ci_upper < floor
            else:
                expected = row.coverage_ci_lower > ceiling
            assert bool(row.passed) is bool(expected), (
                f"{row.property}/{row.cell} publishes passed={row.passed} against its own endpoint"
            )

        root_n = published.loc[published["property"] == "root_n_and_efficiency"]
        for row in root_n.itertuples():
            expected = (
                # Resolved on either side, which is the rule ``apply_shared_verdicts`` applies:
                # a control size established as sub-nominal is a published limitation and one
                # established as adequate is an improvement.  Only a straddling interval says
                # nothing, and only that fails.
                (
                    row.coverage_ci_upper < 1.0 - study.margins.alpha
                    or row.coverage_ci_lower >= study.margins.coverage_floor
                )
                if row.role == "control"
                else (
                    bool(row.bias_equivalent)
                    and row.coverage_ci_lower >= study.margins.coverage_floor
                    and study.margins.se_ratio_sanity[0]
                    <= row.se_ratio
                    <= study.margins.se_ratio_sanity[1]
                )
            )
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own root-n endpoint"
            )

        # A ladder rung answers to coverage and a rate row to its fitted slope, and the two
        # roles answer in opposite directions.  Checked here rather than left to the family's
        # classification above: listing a family as endpoint-gated says only that its rule is
        # not bias equivalence, and a family with no check of its own is the state the
        # ``unclassified`` assertion exists to prevent one step earlier.
        contraction = published.loc[published["property"] == "double_robust_contraction"]
        for row in contraction.itertuples():
            if str(row.cell).startswith("rate_"):
                contracts = row.slope_ci_upper < 0.0
                expected = (not contracts) if row.role == "control" else contracts
            elif row.role == "control":
                expected = row.coverage_ci_upper < study.margins.coverage_floor
            else:
                expected = row.coverage_ci_lower >= study.margins.coverage_floor
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own contraction endpoint"
            )

        # One family, four rules, and the cell's last segment names the rule.  The growth row
        # has no bias of its own: it answers to the interval of its signed growth.
        one_wrong = published.loc[published["property"] == property_verdicts.ONE_WRONG_FAMILY]
        for row in one_wrong.itertuples():
            kind = property_verdicts.one_wrong_kind(str(row.cell))
            floor = row.coverage_ci_lower >= study.margins.coverage_floor
            if kind == "growth":
                expected = row.growth_ci_lower > 0.0
            elif kind == "first_order":
                low, high = property_verdicts.UNION_MODEL_SE_BAND
                beyond = (
                    row.bias_ci_upper < -row.bias_margin
                    if row.predicted_sign < 0
                    else row.bias_ci_lower > row.bias_margin
                )
                expected = beyond and low <= row.se_ratio <= high
            elif kind == "conservative":
                expected = (
                    row.se_ratio_ci_lower > study.margins.calibration_se_ratio[1]
                    and floor
                    and bool(row.bias_equivalent)
                )
            else:
                expected = (
                    floor
                    and bool(row.bias_equivalent)
                    and study.margins.se_ratio_sanity[0]
                    <= row.se_ratio
                    <= study.margins.se_ratio_sanity[1]
                )
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own one-wrong endpoint"
            )

        # The EP studies' log ISE ratios (P1 part (b)): a positive answers to its one-sided
        # upper bound below the declared margin, a control to its lower bound above it, and a
        # diagnostic row states no verdict.
        oracle = published.loc[published["property"] == "oracle_comparison"]
        for row in oracle.itertuples():
            if row.role == "positive":
                expected = row.ratio_upper < row.margin
            elif row.role == "control":
                expected = row.ratio_lower > row.margin
            else:
                expected = True
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own ratio bound"
            )
        # ``ep-assessment``: the calibration slope's interval inside the declared band, the
        # stretched control's upper end below the band's floor, and a sign share's
        # Clopper-Pearson lower end at or above its floor.
        readings = published.loc[published["property"].isin({"calibration", "risk_comparison"})]
        if study.slug == "learned-regimen-fold-covariance":
            # X335 names a family ``calibration`` too. Its own rule below checks it.
            readings = readings.iloc[:0]
        for row in readings.itertuples():
            if row.role == "diagnostic":
                expected = True
            elif row.property == "risk_comparison":
                expected = row.reading_lower >= row.threshold
            elif row.role == "control":
                expected = row.reading_upper < row.threshold
            else:
                low, high = study.runner().CALIBRATION_BAND
                expected = low < row.reading_lower and row.reading_upper < high
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own reading"
            )

        # ``learner-assessment-point`` (X130): each gated row reads a rule across cells (the
        # ladder's separation and scaled identity, the tuning slope with its permutation
        # control), so its verdict is recomputed from the committed rows by the study's own
        # rule functions; every other row of those families is a reading that cannot fail.
        learner = published["property"].isin({"learner_ladder", "learner_drift_tuning"})
        if learner.any():
            module = study.properties()
            rows = read_rows(study.artifact("property-replicates.parquet"))
            expected_learner = {
                ("learner_ladder", "P-ins__top"): module.separation_holds(rows),
                ("learner_ladder", "P-ok__scaled_top"): module.scaled_holds(rows),
            }
            reading = module.slope_readings(rows)
            slope = bool(reading["passed"]) and float(reading["permuted_share"]) <= 0.10
            for pipeline in ("P-slow", "P-ok"):
                expected_learner["learner_drift_tuning", f"{pipeline}__tool"] = slope
            for row in published.loc[learner].itertuples():
                expected = expected_learner.get((row.property, row.cell), True)
                assert row.role != "positive" or (row.property, row.cell) in expected_learner, (
                    f"{row.cell} is gated by no rule this test recomputes"
                )
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own rule"
                )

        # ``learner-assessment-longitudinal`` (X130 Part C): as the dose study, each gated row
        # reads a rule across cells (a binomial count against a range or a cap, a pair of
        # Clopper-Pearson intervals, an exact identity), recomputed from the committed rows by
        # the study's own ``verdicts``. Only a gated rule's own cell is positive; the valid side
        # of a separation rule is a reading.
        longitudinal = published["property"].str.startswith("longitudinal_")
        if longitudinal.any():
            module = study.properties()
            from tests.studies import learner_assessment_longitudinal as longitudinal_study

            record = longitudinal_study.PILOT_RECORD
            rows = read_rows(study.artifact("property-replicates.parquet"))
            shown = module.verdicts(rows, record)
            expected_longitudinal = {
                cell: bool(shown[rule]["passed"])
                for rule, cell in module.rule_cells(record).items()
                if shown[rule]["gated"]
            }
            for row in published.loc[longitudinal].itertuples():
                key = (row.property, row.cell)
                assert row.role != "positive" or key in expected_longitudinal, (
                    f"{row.cell} is gated by no rule this test recomputes"
                )
                assert bool(row.passed) is expected_longitudinal.get(key, True), (
                    f"{row.cell} publishes passed={row.passed} against its own rule"
                )

        # ``learner-assessment-dose`` (X130 Part B): each gated row reads a rule across cells (a
        # binomial count against a declared range, a pair of Clopper-Pearson intervals, an exact
        # identity), so its verdict is recomputed from the committed rows by the study's own
        # rule functions. The valid side of a separation rule is positive because the rule reads
        # it, and carries no verdict of its own; every other row is a reading.
        dose = published["property"].isin(
            {"dose_coverage", "dose_balance", "dose_oracle", "dose_ladder"}
        )
        if dose.any():
            module = study.properties()
            rows = read_rows(study.artifact("property-replicates.parquet"))
            verdicts = module.rule_verdicts(rows)
            expected_dose = {cell: verdicts[rule] for rule, cell in module.RULE_CELLS.items()}
            read_sides = {
                ("dose_coverage", "Q-ok__coverage"),
                ("dose_balance", "Q-ratio-ok__balance"),
                ("dose_ladder", "Q-ok__top"),
                ("dose_ladder", "Q-ok-C__top"),
                ("dose_ladder", "Q-ok-M__top"),
            }
            for row in published.loc[dose].itertuples():
                key = (row.property, row.cell)
                assert row.role != "positive" or key in expected_dose or key in read_sides, (
                    f"{row.cell} is gated by no rule this test recomputes"
                )
                assert bool(row.passed) is bool(expected_dose.get(key, True)), (
                    f"{row.cell} publishes passed={row.passed} against its own rule"
                )

        # ``learner-assessment-families`` (X130 Part D): as the dose study, each gated row
        # reads a rule across cells (a binomial count against a range or a pilot cap, a pair of
        # Clopper-Pearson intervals, an exact identity), recomputed from the committed rows by
        # the study's own ``verdicts``. Only a gated rule's own cell is positive; the comparisons
        # its rules read are readings.
        families = published["property"].isin(
            {"families_history", "families_oracle", "families_ladder"}
        )
        if families.any():
            module = study.properties()
            from tests.studies import learner_assessment_families as families_study

            record = families_study.PILOT_RECORD
            rows = read_rows(study.artifact("property-replicates.parquet"))
            shown = module.verdicts(rows, record)
            expected_families = {
                cell: bool(shown[rule]["passed"])
                for rule, cell in module.rule_cells(record).items()
                if shown.get(rule, {}).get("gated")
            }
            for row in published.loc[families].itertuples():
                key = (row.property, row.cell)
                assert row.role != "positive" or key in expected_families, (
                    f"{row.cell} is gated by no rule this test recomputes"
                )
                assert bool(row.passed) is expected_families.get(key, True), (
                    f"{row.cell} publishes passed={row.passed} against its own rule"
                )

        # ``learner-assessment-reassignment`` (X130 A3): each rule reads a count over an arm's
        # samples, or their mean bias, and its rule cell is checked against the readings and the
        # entries it summarizes, so its verdict is recomputed from the committed rows by the
        # study's own rule functions; the readings and entries are diagnostic.
        reassignment = published["property"] == "reassignment_rules"
        if reassignment.any():
            module = study.properties()
            rows = read_rows(study.artifact("property-replicates.parquet"))
            verdicts = module.rule_verdicts(rows)
            expected_rules = {cell: verdicts[rule] for rule, cell in module.RULE_CELLS.items()}
            for row in published.loc[reassignment].itertuples():
                key = (row.property, row.cell)
                assert key in expected_rules, f"{row.cell} is gated by no rule this test recomputes"
                assert bool(row.passed) is bool(expected_rules[key]), (
                    f"{row.cell} publishes passed={row.passed} against its own rule"
                )

        # ``inverse-weight-calibration`` (X132 Part A): a rate cell's verdict is its one-sided
        # 99% Clopper-Pearson bound against its ceiling or floor, recomputed here from its own
        # count by the study's rule; B1's is its bootstrap interval in ``gates.csv`` against
        # the band. The readings named C are diagnostic.
        weights = published["property"].isin({"inverse_weight", "balance"})
        if weights.any():
            # X132 Part B's longitudinal and Part C's families studies share the families and
            # the rule (no ratio cell).
            assert study.slug in {
                "inverse-weight-calibration",
                "inverse-weight-calibration-longitudinal",
                "inverse-weight-calibration-families",
            }, (
                f"{study.slug} reuses the inverse_weight or balance family name, which only "
                f"X132's studies' rule below checks; give it its own per-row rule"
            )
            declared = study.runner()
            gates = pd.read_csv(study.artifact(declared.GATES_ARTIFACT)).set_index("cell")
            for row in published.loc[weights].itertuples():
                cell = declared.CELLS[str(row.cell)]
                if not cell.gated:
                    assert row.role == property_verdicts.DIAGNOSTIC_ROLE, row.cell
                    expected = True
                elif cell.rule == getattr(declared, "RATIO", None):
                    low, high = gates.loc[cell.name, ["low", "high"]]
                    expected = declared.RATIO_BAND[0] <= low and high <= declared.RATIO_BAND[1]
                else:
                    count = round(row.rejection_rate * row.replicates)
                    expected = declared.passes(cell, count, int(row.replicates))
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own rule"
                )

        # ``cumulative-bound-omission`` (X340): a positive cell passes when each of its own gates
        # passes. The gates are recomputed from the committed rows and held to ``gates.csv``.
        omission = published["property"] == "cumulative_bound_omission"
        if omission.any():
            assert study.slug == "cumulative-bound-omission", (
                f"{study.slug} reuses the cumulative_bound_omission family name, which only X340's "
                f"rule below checks; give it its own per-row rule"
            )
            declared = study.runner()
            rows = read_rows(study.artifact("property-replicates.parquet"))
            keys = ["cell", "gate", "verdict"]
            recomputed = declared.design.gate_table(study.properties().fit_records(rows))[keys]
            committed = pd.read_csv(study.artifact(declared.GATES_ARTIFACT))[keys]
            assert recomputed.to_numpy().tolist() == committed.to_numpy().tolist(), (
                "gates.csv is not the gate table its committed rows render"
            )
            expected_cells = study.properties().cell_verdicts(rows)
            for row in published.loc[omission].itertuples():
                gated = row.role != property_verdicts.DIAGNOSTIC_ROLE
                assert (row.cell in expected_cells) is gated, f"{row.cell} has the wrong role"
                assert bool(row.passed) is expected_cells.get(row.cell, True), (
                    f"{row.cell} publishes passed={row.passed} against its own gates"
                )

        # ``msm-cumulative-bound`` (X338): the same rule on its own family, whose bounded cell of
        # ``O`` also turns red at an ordinary stop.
        coefficients = published["property"] == "msm_cumulative_bound"
        if coefficients.any():
            assert study.slug == "msm-cumulative-bound", (
                f"{study.slug} reuses the msm_cumulative_bound family name, which only X338's "
                f"rule below checks; give it its own per-row rule"
            )
            declared = study.runner()
            rows = read_rows(study.artifact("property-replicates.parquet"))
            # The probabilities round by library version, and every count and verdict is exact.
            pd.testing.assert_frame_equal(
                declared.design.gate_table(study.properties().fit_records(rows)),
                pd.read_csv(study.artifact(declared.GATES_ARTIFACT)),
                check_dtype=False,
                rtol=1e-6,
                atol=1e-9,
                obj="gates.csv against the gate table of its committed rows",
            )
            own = published.loc[coefficients]
            assert sorted(own.cell) == sorted(declared.PROPERTY_CELLS[declared.FAMILY])
            expected_cells = study.properties().cell_verdicts(rows)
            for row in own.itertuples():
                gated = row.role != property_verdicts.DIAGNOSTIC_ROLE
                assert (row.cell in expected_cells) is gated, f"{row.cell} has the wrong role"
                assert bool(row.passed) is expected_cells.get(row.cell, True), (
                    f"{row.cell} publishes passed={row.passed} against its own gates"
                )
                assert bool(row.property_passed) is all(expected_cells.values())

        # ``cumulative-bound-rate`` (X164-F5): a positive cell passes when every gate that
        # reads it passes. The gates are recomputed here from the committed rows by the study's
        # own gate table and held to ``gates.csv``; a cell no gate reads is diagnostic.
        bound = published["property"] == "cumulative_bound_rate"
        if bound.any():
            assert study.slug == "cumulative-bound-rate", (
                f"{study.slug} reuses the cumulative_bound_rate family name, which only "
                f"X164-F5's rule below checks; give it its own per-row rule"
            )
            declared = study.runner()
            rows = read_rows(study.artifact("property-replicates.parquet"))
            recomputed = declared.gate_table(rows).set_index("gate")["verdict"]
            committed = pd.read_csv(study.artifact(declared.GATES_ARTIFACT)).set_index("gate")
            assert recomputed.to_dict() == committed["verdict"].to_dict(), (
                "gates.csv is not the gate table its committed rows render"
            )
            expected_cells = study.properties().cell_verdicts(rows)
            for row in published.loc[bound].itertuples():
                if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                    assert row.cell not in expected_cells, f"{row.cell} is gated and diagnostic"
                    expected = True
                else:
                    assert row.cell in expected_cells, f"{row.cell} is gated by no gate"
                    expected = expected_cells[row.cell]
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own gates"
                )

        # ``snmm-near-floor`` (X231): a gated or control cell passes when every gate that decides
        # it passes. The gates are recomputed from the committed rows and held to ``gates.csv``.
        near_floor = published["property"] == "near_floor_calibration"
        if near_floor.any():
            assert study.slug == "snmm-near-floor", (
                f"{study.slug} reuses the near_floor_calibration family name, which only X231's "
                f"rule below checks; give it its own per-row rule"
            )
            declared = study.runner()
            rows = read_rows(study.artifact("property-replicates.parquet"))
            committed = pd.read_csv(study.artifact(declared.GATES_FILE))
            # Values, interval ends and limits as well as verdicts: the bootstrap is seeded.
            pd.testing.assert_frame_equal(
                declared.gate_table(rows), committed, check_dtype=False, rtol=1e-6
            )
            decided = committed.groupby("cell")["passed"].all()
            gated = published.loc[near_floor & (published["role"] != "diagnostic")]
            assert set(gated["cell"]) == set(decided.index)
            for row in gated.itertuples():
                assert bool(row.passed) is bool(decided[row.cell]), row.cell
            assert published.loc[near_floor & (published["role"] == "diagnostic"), "passed"].all()

        # ``snmm-clustered-thin`` (X318): the same rule on its own family.
        clustered_thin = published["property"] == "clustered_thin_calibration"
        if clustered_thin.any():
            assert study.slug == "snmm-clustered-thin", (
                f"{study.slug} reuses the clustered_thin_calibration family name, which only X318's "
                f"rule below checks; give it its own per-row rule"
            )
            declared = study.runner()
            # The columns the gates read: the 3.4 million rows are 25 columns wide.
            read = ["cell", "replicate", "covered", "estimate", "std_error", "width"]
            read += ["fit_attempts", "lost_withheld", "lost_unclassified"]
            rows = read_rows(study.artifact("property-replicates.parquet"), columns=read)
            table = declared.gate_table(rows)
            recomputed = table.set_index(["gate", "cell"])["passed"]
            committed = pd.read_csv(study.artifact(declared.GATES_FILE))
            verdicts = committed.set_index(["gate", "cell"])["passed"]
            assert recomputed.to_dict() == verdicts.to_dict(), (
                "gates.csv is not the gate table its committed rows render"
            )
            values = ["gate", "cell", "value", "ci_lower", "ci_upper"]
            pd.testing.assert_frame_equal(table[values], committed[values], rtol=1e-6)
            decided = committed.groupby("cell")["passed"].all()
            gated = published.loc[clustered_thin & (published["role"] != "diagnostic")]
            assert set(gated["cell"]) == set(decided.index)
            for row in gated.itertuples():
                assert bool(row.passed) is bool(decided[row.cell]), row.cell
            reported = published.loc[clustered_thin & (published["role"] == "diagnostic")]
            assert reported["passed"].all()

        # ``snmm-few-rows`` (X327): the same rule on its own family.
        few_rows = published["property"] == "few_rows_calibration"
        if few_rows.any():
            assert study.slug == "snmm-few-rows", (
                f"{study.slug} reuses the few_rows_calibration family name, which only X327's "
                f"rule below checks; give it its own per-row rule"
            )
            declared = study.runner()
            # The columns the gates read: the rows are wider.
            read = ["cell", "replicate", "covered", "estimate", "std_error", "returned"]
            read += ["constant", "mismatched", "fit_attempts", "lost_unclassified"]
            rows = read_rows(study.artifact("property-replicates.parquet"), columns=read)
            table = declared.gate_table(rows)
            committed = pd.read_csv(study.artifact(declared.GATES_FILE))
            # Values, interval ends and limits as well as verdicts: the bootstrap is seeded.
            pd.testing.assert_frame_equal(table, committed, check_dtype=False, rtol=1e-6)
            decided = committed.groupby("cell")["passed"].all()
            gated = published.loc[few_rows & (published["role"] != "diagnostic")]
            assert set(gated["cell"]) == set(decided.index)
            for row in gated.itertuples():
                assert bool(row.passed) is bool(decided[row.cell]), row.cell
            reported = published.loc[few_rows & (published["role"] == "diagnostic")]
            assert reported["passed"].all()

        # ``learned-rule-optimal-regret`` (X331): coverage alone, against the band, the floor or,
        # for the two controls, the floor from below.
        regret = published["property"].isin(REGRET_PROPERTIES)
        if regret.any():
            assert study.slug == "learned-rule-optimal-regret", (
                f"{study.slug} reuses a family name of X331, which only the rule below checks; "
                f"give it its own per-row rule"
            )
            for row in published.loc[regret].itertuples():
                if row.property == "allowance_necessity":
                    assert row.role == "control", row.cell
                    expected = row.coverage_ci_upper < 0.92
                else:
                    assert row.role == "positive", row.cell
                    expected = row.coverage_ci_lower >= 0.92
                    if row.property == "regret_coverage":
                        expected = expected and row.coverage_ci_upper <= 0.98
                assert bool(row.passed) is bool(expected), f"{row.property}/{row.cell}"

        # ``learned-regimen-fold-covariance`` (X335): every leg that a row's description names,
        # against the intervals and counts on its own row.
        if study.slug == "learned-regimen-fold-covariance":
            assert {(row.property, row.cell) for row in published.itertuples()} == {
                (family, cell) for family, cells in study.property_cells.items() for cell in cells
            }
            for row in published.loc[published["property"] != "limits"].itertuples():
                _, required = descriptions.STUDY_CELLS[study.slug, row.property, row.cell]
                if row.property in ("coverage", "calibration"):
                    assert ("SE-ratio" in required) == (row.cell != "U8"), row.cell
                assert row.role == ("control" if row.property == "controls" else "positive")
                expected = _learned_regimen_verdict(row)
                assert bool(row.passed) is expected, f"{row.property}/{row.cell}"

        # ``learned-rule-fold-covariance`` (X332): the coverage floor of every gated row, the band
        # of a settled law, the SE-ratio band where the row's description names it, and the two
        # kinds of control, each against the interval on its own row.
        fold_covariance = published["property"].isin(FOLD_COVARIANCE_PROPERTIES)
        if fold_covariance.any():
            assert study.slug == "learned-rule-fold-covariance", (
                f"{study.slug} reuses a family name of X332, which only the rule below checks; "
                f"give it its own per-row rule"
            )
            for row in published.loc[fold_covariance].itertuples():
                _, required = descriptions.STUDY_CELLS[study.slug, row.property, row.cell]
                if row.property == "term_necessity":
                    assert row.role == "control", row.cell
                    squares = row.cell.endswith("squared_transfers")
                    expected = (
                        row.se_ratio_ci_lower > 1.07 if squares else row.coverage_ci_upper < 0.92
                    )
                else:
                    assert row.role == "positive", row.cell
                    expected = row.coverage_ci_lower >= 0.92
                    if row.property == "settled_calibration":
                        expected = expected and row.coverage_ci_upper <= 0.98
                    if "SE-ratio" in required:
                        expected = (
                            expected
                            and row.se_ratio_ci_lower >= 0.93
                            and row.se_ratio_ci_upper <= 1.07
                        )
                assert bool(row.passed) is bool(expected), f"{row.property}/{row.cell}"

        # ``clustered-arm-reference`` (X313): the same rule on its own family.
        clustered_arm = published["property"] == "clustered_arm_calibration"
        if clustered_arm.any():
            assert study.slug == "clustered-arm-reference", (
                f"{study.slug} reuses the clustered_arm_calibration family name, which only X313's "
                f"rule below checks; give it its own per-row rule"
            )
            declared = study.runner()
            # The columns the gates read: the 5.1 million rows are wider.
            read = ["cell", "replicate", "covered", "estimate", "std_error", "count", "widening"]
            read += ["labelled", "row_floor", "count_floor", "fit_attempts"]
            rows = read_rows(study.artifact("property-replicates.parquet"), columns=read)
            table = declared.gate_table(rows)
            committed = pd.read_csv(study.artifact(declared.GATES_FILE))
            # Values, interval ends and limits as well as verdicts: the bootstrap is seeded.
            pd.testing.assert_frame_equal(table, committed, check_dtype=False, rtol=1e-6)
            decided = committed.groupby("cell")["passed"].all()
            gated = published.loc[clustered_arm & (published["role"] != "diagnostic")]
            assert set(gated["cell"]) == set(decided.index)
            for row in gated.itertuples():
                assert bool(row.passed) is bool(decided[row.cell]), row.cell
            reported = published.loc[clustered_arm & (published["role"] == "diagnostic")]
            assert reported["passed"].all()

        # ``projection-thin-cells`` (X319) and ``replicate-thin-projections`` (X336): the same rule,
        # each on its own family.
        owners = {
            "thin_projection_calibration": "projection-thin-cells",
            "replicate_projection_calibration": "replicate-thin-projections",
        }
        thin_projection = published["property"].isin(owners)
        if thin_projection.any():
            assert {owners[name] for name in published.loc[thin_projection, "property"]} == {
                study.slug
            }, (
                f"{study.slug} reuses a family name of X319 or X336, which only the rule below checks; "
                f"give it its own per-row rule"
            )
            declared = study.runner()
            # The columns the gates read, on the cells the budget verifies: the standard-error gates
            # of every cell take six minutes of bootstrap draws.
            read = [
                "property",
                "cell",
                "replicate",
                "covered",
                "rejected",
                "estimate",
                "std_error",
                "width",
            ]
            read += ["fit_attempts", "lost_withheld", "lost_unclassified"]
            cells = _verified(study)
            assert cells is not None
            path = study.artifact("property-replicates.parquet")
            table = declared.gate_table(verification.read_cells(path, cells, read))
            recomputed = table.set_index(["gate", "cell"])["passed"]
            every = pd.read_csv(study.artifact(declared.GATES_FILE))
            chosen = every["cell"].isin({name for _, name in cells})
            committed = every.loc[chosen].reset_index(drop=True)
            verdicts = committed.set_index(["gate", "cell"])["passed"]
            assert recomputed.to_dict() == verdicts.to_dict(), (
                "gates.csv is not the gate table its committed rows render"
            )
            values = ["gate", "cell", "value", "ci_lower", "ci_upper"]
            pd.testing.assert_frame_equal(table[values], committed[values], rtol=1e-6)
            decided = every.groupby("cell")["passed"].all()
            gated = published.loc[thin_projection & (published["role"] != "diagnostic")]
            assert set(gated["cell"]) == set(decided.index)
            for row in gated.itertuples():
                assert bool(row.passed) is bool(decided[row.cell]), row.cell
            reported = published.loc[thin_projection & (published["role"] == "diagnostic")]
            assert reported["passed"].all()

        # ``working-model-few-events`` (X343): the same rule on its two families, from every row.
        silent = published["property"].isin(("silent_outcome_rule", "thin_hazard_calibration"))
        if silent.any():
            assert study.slug == "working-model-few-events", (
                f"{study.slug} reuses a family name of X343, which only the rule below checks; give it "
                f"its own per-row rule"
            )
            declared = study.runner()
            table = declared.gate_table(
                pd.read_parquet(study.artifact("property-replicates.parquet"))
            )
            committed = pd.read_csv(study.artifact(declared.GATES_FILE))
            pd.testing.assert_frame_equal(table, committed, check_dtype=False, rtol=1e-6)
            decided = committed.groupby("cell")["passed"].all()
            gated = published.loc[published["role"] != "diagnostic"]
            assert set(gated["cell"]) == set(decided.index)
            for row in gated.itertuples():
                assert bool(row.passed) is bool(decided[row.cell]), row.cell
            assert published.loc[published["role"] == "diagnostic", "passed"].all()

        # ``outcome-floor-targeting`` (X337): the same rule on its own family.
        outcome_floor = published["property"] == "outcome_floor"
        if outcome_floor.any():
            assert study.slug == "outcome-floor-targeting", (
                f"{study.slug} reuses the outcome_floor family name, which only X337's rule below "
                f"checks; give it its own per-row rule"
            )
            declared = study.runner()
            table = declared.gate_table(read_rows(study.artifact("property-replicates.parquet")))
            committed = pd.read_csv(study.artifact(declared.GATES_FILE))
            # Values, interval ends and limits as well as verdicts: the bootstrap is seeded.
            pd.testing.assert_frame_equal(table, committed, check_dtype=False, rtol=1e-6)
            decided = committed.groupby("cell")["passed"].all()
            gated = published.loc[outcome_floor & (published["role"] != "diagnostic")]
            assert set(gated["cell"]) == set(decided.index)
            for row in gated.itertuples():
                assert bool(row.passed) is bool(decided[row.cell]), row.cell
            reported = published.loc[outcome_floor & (published["role"] == "diagnostic")]
            assert reported["passed"].all()

        # ``thin-node-supplement`` (X353): the same rule on its own family.
        thin_node = published["property"] == "thin_node_supplement"
        if thin_node.any():
            assert study.slug == "thin-node-supplement", (
                f"{study.slug} reuses the thin_node_supplement family name, which only X353's rule "
                f"below checks; give it its own per-row rule"
            )
            declared, properties = study.runner(), study.properties()
            records = properties.fit_records(
                read_rows(study.artifact("property-replicates.parquet"))
            )
            for name, table in (
                (declared.GATES_ARTIFACT, declared.design.gate_table(records)),
                (declared.READINGS_ARTIFACT, declared.design.reading_table(records)),
                (declared.STATUSES_ARTIFACT, declared.design.status_table(records)),
            ):
                committed = pd.read_csv(study.artifact(name))
                pd.testing.assert_frame_equal(
                    table.reset_index(drop=True), committed, check_dtype=False, rtol=1e-6
                )
            gates = pd.read_csv(study.artifact(declared.GATES_ARTIFACT))
            names = [declared.cell_name(g.cell, g.horizon, g.arm) for g in gates.itertuples()]
            decided = (gates["verdict"] == "pass").groupby(names).all()
            gated = published.loc[thin_node & (published["role"] != "diagnostic")]
            assert set(gated["cell"]) == set(decided.index)
            for row in gated.itertuples():
                assert bool(row.passed) is bool(decided[row.cell]), row.cell
            reported = published.loc[thin_node & (published["role"] == "diagnostic")]
            assert reported["passed"].all()

        gain = published.loc[
            (published["property"] == "efficiency_gain")
            & published["role"].isin(["positive", "control"])
        ]
        for row in gain.itertuples():
            below = row.spread_ratio_ci_upper < row.spread_ratio_boundary
            expected = below if row.role == "positive" else not below
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own spread ratio"
            )

        accuracy = published.loc[
            published["property"].isin(["known_mechanism_accuracy", "known_score_accuracy"])
        ]
        for row in accuracy.itertuples():
            if row.role == "control":
                expected = bool(row.bias_discriminated)
            else:
                expected = (
                    bool(row.bias_equivalent)
                    and row.coverage_ci_lower >= study.margins.coverage_floor
                    and study.margins.se_ratio_sanity[0]
                    <= row.se_ratio
                    <= study.margins.se_ratio_sanity[1]
                )
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own accuracy endpoints"
            )
        bootstrap = published.loc[published["property"] == "bootstrap_coverage"]
        for row in bootstrap.itertuples():
            expected = row.coverage_ci_lower >= study.margins.coverage_floor
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own coverage floor"
            )

        mechanism_term = published.loc[published["property"] == "mechanism_term_necessity"]
        for row in mechanism_term.itertuples():
            if row.role == "control":
                expected = row.se_ratio_ci_upper < study.margins.calibration_se_ratio[0]
            else:
                low, high = study.properties().EFFICIENCY_RATIO_BAND
                expected = low <= row.se_ratio_ci_lower <= row.se_ratio_ci_upper <= high
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own SE-ratio endpoint"
            )

        targeting = published.loc[published["property"] == "mechanism_targeting"]
        for row in targeting.itertuples():
            if row.role == "control":
                expected = bool(_with_alternative(row, row.bias_discriminated)) and (
                    row.bias_ci_lower > 0.0
                )
            else:
                low, high = study.properties().EFFICIENCY_RATIO_BAND
                expected = bool(row.bias_equivalent) and (
                    low <= row.se_ratio_ci_lower <= row.se_ratio_ci_upper <= high
                )
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own targeting endpoints"
            )

        single = published.loc[published["property"] == "single_robustness"]
        positive = single.loc[single["role"] == "positive"]
        if not positive.empty:
            own = [bool(value) for value in positive["bias_equivalent"]]
            assert [bool(value) for value in positive["passed"]] == own, (
                f"{study.slug}: a single_robustness row's verdict is not its own bias rule"
            )
            assert set(single["property_passed"].map(bool)) == {all(own)}, (
                f"{study.slug}: the single_robustness family verdict is not the joint rule"
            )

        # Fix-6's stratified contraction ladder.  A level row answers to its own SE-ratio
        # interval (coverage is published beside the coverage its bias implies, never gated),
        # a control rung states no verdict, and a rate row answers to the reading of its own
        # slope interval.  Recomputed from the published endpoints with the module's constants.
        ladder = published.loc[published["property"] == "stratified_contraction"]
        if not ladder.empty:
            from tests.studies import stratified_drtmle_foldwise_ladder as unit_s

            sanity = study.margins.se_ratio_sanity
            for row in ladder.itertuples():
                half_width = (row.slope_ci_upper - row.slope_ci_lower) / 2
                label = str(row.cell).split("__", 1)[0]
                if "__rate_" not in str(row.cell):
                    expected = row.role == "control" or (
                        sanity[0] <= row.se_ratio_ci_lower <= row.se_ratio_ci_upper <= sanity[1]
                    )
                elif label not in unit_s.READ_LABELS:
                    expected = True
                elif row.role == "control":
                    expected = row.slope_ci_upper >= unit_s.FIRST_ORDER_SLOPE
                else:
                    expected = (
                        half_width <= unit_s.RESOLUTION_TARGET
                        and row.slope_ci_upper < unit_s.FIRST_ORDER_SLOPE
                    )
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own ladder endpoint"
                )
                # The role follows the cell: the both-wrong rungs are the controls.
                assert row.role == ("control" if "both_wrong" in str(row.cell) else "positive"), (
                    f"{row.cell} publishes role={row.role!r} against its own cell"
                )
                # The published reading agrees with the verdict.  A level control and an unread
                # rate row state no reading; every other row passes iff its reading is clean.
                rate = "__rate_" in str(row.cell)
                if (not rate and row.role == "control") or (
                    rate and label not in unit_s.READ_LABELS
                ):
                    assert row.reading == unit_s.NOT_READ, (
                        f"{row.cell} publishes reading={row.reading!r} on a row it does not read"
                    )
                else:
                    clean = row.reading in {
                        unit_s.CLEAN,
                        unit_s.CONSISTENT,
                        unit_s.FAILS_TO_CONTRACT,
                    }
                    assert bool(row.passed) is clean, (
                        f"{row.cell} publishes passed={row.passed} beside reading={row.reading!r}"
                    )

        # Unconditional over every study with calibration cells.  Guarding this block on the
        # presence of the efficiency columns left a study that publishes no exact ratio with
        # *no* reader of its calibration verdicts at all.
        calibration = published.loc[published["property"] == "interval_calibration"]
        if not calibration.empty:
            # A band exists only where the study declares a noise control *and* claims the
            # ratio, which mirrors the guard ``claims.thresholds`` publishes the band under.
            noise_declared = any(
                cell.endswith("noise_control")
                for cell in study.property_cells.get("interval_calibration", ())
            )
            band = (
                study.properties().EFFICIENCY_RATIO_BAND
                if (noise_declared and study.calibration_efficiency_ratio)
                else None
            )
            # A row can be red only through the worst case of the failure accounting: its own
            # endpoints are in band, and the replicates the package refused could move the
            # ratio out of it.  ``passed`` then reads False beside endpoints that pass, and
            # the accounting row names ``worst case fails`` as the reason.
            worst_case = _worst_case_only(study)
            for row in calibration.itertuples():
                if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                    # A reported row of the family carries no claim, so it must not publish
                    # a red verdict.
                    assert bool(row.passed) and bool(row.property_passed), (
                        f"{row.cell} is a diagnostic row and publishes a verdict"
                    )
                    continue
                # The trailing suffix, not ``split("__", 1)[1]``.  ``canonical-tmle`` names its
                # cell ``correctly_specified`` and ``shift-policies`` names its control
                # ``shrunken_se_control``, with no ``__`` at all, while the longitudinal
                # studies use two-part prefixes such as ``dynamic__correctly_specified``.
                # ``rsplit`` reads all three.
                suffix = row.cell.rsplit("__", 1)[-1]
                # ``mtp-tuning`` declares two more below-band controls: the curve without the
                # tuning term, and the fold-average rows scored on the population target.
                # ``learned-rule-compositions`` declares the row-level SE that ignores the
                # clusters, and ``learned-rule-split-mean`` the mean single-split SE over
                # sqrt(R), which treats the splits as independent. ``fold-evaluated-strata``
                # declares the stratum curve without its fold share and the marginal curve
                # without its share term. ``learned-rule-in-sample`` declares an interpolating
                # learner fitted in sample, read with its own curve's SE.
                cv_lower = getattr(row, "cv_ci_lower", float("nan"))
                if pd.notna(cv_lower):
                    # R1 ``riesz_tmle`` studies read calibration on the control-variate leg:
                    # its SE-ratio interval in band with the coverage interval for a positive,
                    # wholly below the band for the plug-in-only control.
                    low, high = study.margins.calibration_se_ratio
                    if suffix == "plugin_only_control":
                        expected = row.cv_ci_upper < low
                    else:
                        assert row.role == "positive", (
                            f"{row.cell} is neither a declared control nor a positive arm"
                        )
                        expected = (
                            low <= cv_lower <= row.cv_ci_upper <= high
                            and study.margins.calibration_coverage[0]
                            <= row.coverage_ci_lower
                            <= row.coverage_ci_upper
                            <= study.margins.calibration_coverage[1]
                        )
                elif suffix in (
                    "shrunken_se_control",
                    "term_dropped_control",
                    "population_truth_control",
                    "row_variance_control",
                    "independent_splits_control",
                    "unnormalised_curve_control",
                    "share_dropped_control",
                    "interpolating_control",
                    "mar_variance_control",
                    "atom_normalisation_control",
                    "atom_term_dropped_control",
                ):
                    # ``mtp-tuning-extensions`` declares node 2's term with the continuous
                    # sub-density mis-normalised, and the curve without the atom term.
                    expected = row.se_ratio_ci_upper < study.margins.calibration_se_ratio[0]
                elif suffix in (
                    "inflated_se_control",
                    "continuity_form_control",
                    "untargeted_control",
                ):
                    # ``composite-tmle-targets`` reads the untargeted plug-in with the targeted
                    # standard error, which overstates its spread.
                    # ``mtp-tuning-extensions`` adds the continuity form of node 2's tuner
                    # influence at a quantile on the atom, which must read above the band.
                    expected = row.se_ratio_ci_lower > study.margins.calibration_se_ratio[1]
                elif suffix in (
                    "wrong_gamma_control",
                    "validation_rule_control",
                    "both_wrong_control",
                    "pre_fix_control",
                    "pooled_tuner_truth_control",
                    "respondent_truth_control",
                    "shifted_read_control",
                ):
                    # ``point-mtp-tuning``: a stratum row scored on the pooled tuner's truth,
                    # and the missing-outcome row on the respondent tuner's, must miss.
                    # X82 SH: a smaller Gamma's end read against the declared truth must miss.
                    # X11 PR C (``learned-rule-learners``): a rule learned on the validation
                    # rows that evaluate it is optimistic and must miss its own value.
                    # ``mtp-density-tails``: the DR arms' both-wrong and pre-fix controls must
                    # read coverage below the band. ``deep-ltmle-stack``: the stacked fit read
                    # at the wrong node must miss where its shift is gated.
                    expected = row.coverage_ci_upper < study.margins.calibration_coverage[0]
                elif suffix == "noise_control":
                    expected = (
                        row.efficiency_empirical_ci_lower > band[1]
                        if band is not None
                        else row.se_ratio_ci_upper < study.margins.calibration_se_ratio[0]
                    )
                else:
                    assert row.role == "positive", (
                        f"{row.cell} is neither a declared control nor a positive arm"
                    )
                    expected = (
                        study.margins.calibration_se_ratio[0]
                        <= row.se_ratio_ci_lower
                        <= row.se_ratio_ci_upper
                        <= study.margins.calibration_se_ratio[1]
                        and study.margins.calibration_coverage[0]
                        <= row.coverage_ci_lower
                        <= row.coverage_ci_upper
                        <= study.margins.calibration_coverage[1]
                    )
                    if band is not None:
                        expected = (
                            expected
                            and band[0]
                            <= row.efficiency_empirical_ci_lower
                            <= row.efficiency_empirical_ci_upper
                            <= band[1]
                            and band[0]
                            <= row.efficiency_reported_ci_lower
                            <= row.efficiency_reported_ci_upper
                            <= band[1]
                        )
                if ("interval_calibration", row.cell) in worst_case:
                    expected = False
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its calibration endpoint"
                )

        separate = published.loc[
            published["property"].isin({"clustered_calibration", "weighted_calibration"})
        ]
        low, high = study.margins.calibration_se_ratio
        for row in separate.itertuples():
            if row.role == "control":
                expected = row.se_ratio_ci_upper < low
            else:
                expected = (
                    low <= row.se_ratio_ci_lower <= row.se_ratio_ci_upper <= high
                    and study.margins.calibration_coverage[0]
                    <= row.coverage_ci_lower
                    <= row.coverage_ci_upper
                    <= study.margins.calibration_coverage[1]
                )
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its calibration endpoint"
            )

        # Band calibration and below-nominal joint coverage of pointwise intervals
        # are separate claims. Their acceptance regions overlap.
        joint = published.loc[published["property"] == "simultaneous_coverage"]
        for row in joint.itertuples():
            expected = (
                True
                if row.role == property_verdicts.DIAGNOSTIC_ROLE
                else row.coverage_ci_upper < 1.0 - study.margins.alpha
                if row.role == "control"
                else study.margins.calibration_coverage[0]
                <= row.coverage_ci_lower
                <= row.coverage_ci_upper
                <= study.margins.calibration_coverage[1]
            )
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its joint-coverage endpoint"
            )

        # A false-warning rate and its control read one ceiling from opposite sides: the
        # positive cell must bound its rate below it, and the control must establish that its
        # own rule, on the same fits, rises above it.
        ceiling = study.margins.alpha + study.margins.type_i_margin
        rates = published.loc[published["property"] == property_verdicts.WARNING_RATE_FAMILY]
        for row in rates.itertuples():
            expected = (
                row.rejection_ci_lower > ceiling
                if row.role == "control"
                else row.rejection_ci_upper <= ceiling
            )
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its warning-rate endpoint"
            )

        corrected = published.loc[published["property"] == "corrected_mar_inference"]
        for row in corrected.itertuples():
            expected = (
                bool(row.bias_discriminated)
                if row.role == "control"
                else (
                    bool(row.bias_equivalent)
                    and row.coverage_ci_lower >= study.margins.coverage_floor
                    and study.margins.se_ratio_sanity[0]
                    <= row.se_ratio
                    <= study.margins.se_ratio_sanity[1]
                )
            )
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its corrected-MAR endpoint"
            )

        # ``small-sample-wald``: a coverage row answers to its two legs, the lower leg over every
        # requested fit and the shown fits' upper end, restated here from the declaration rather
        # than read from the module; the paired-gain cells also need the gain's lower bound
        # above 1/2, and the leverage rows an SE-ratio interval containing 1.
        # ``asymmetric-wald`` shares those family names but reads its legs on the first 2,000
        # fits and a tail clause on all 4,000: each side's one-sided miss rate with a 99% lower
        # end at most 0.040. An owner cell also needs its paired gain above 1/2, and a witness
        # passes when its tail clause fails. Restated from the declaration.
        if study.slug == "asymmetric-wald":
            for row in published.itertuples():
                tails = row.below_ci_lower <= 0.04 and row.above_ci_lower <= 0.04
                if row.property == "witness":
                    expected = not tails
                else:
                    expected = (
                        row.lower_leg_ci_lower >= 0.92 and row.leg_shown_ci_upper <= 0.98 and tails
                    )
                    if row.property == "owner_coverage":
                        expected = expected and row.gain_lower > 0.5
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its legs and tails"
                )
        # The R1 ``riesz_tmle`` studies' ``reported`` rows carry no legs and state no verdict.
        ssw = (
            published.iloc[0:0]
            if study.slug == "asymmetric-wald" or study.slug.startswith("riesz-")
            else published
        )
        two_legs = ssw.loc[ssw["property"].isin(SMALL_SAMPLE_TWO_LEG_PROPERTIES)]
        for row in two_legs.itertuples():
            expected = row.lower_leg_ci_lower >= 0.92 and row.shown_ci_upper <= 0.98
            if row.cell in ("boundary_mean", "student_ey1"):
                expected = expected and row.gain_lower > 0.5
            if str(row.cell).startswith("leverage_"):
                expected = expected and row.se_ratio_ci_lower <= 1.0 <= row.se_ratio_ci_upper
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own coverage legs"
            )
        for row in ssw.loc[ssw["property"] == "non_h1"].itertuples():
            expected = (
                row.coverage_ci_upper < 0.90
                if row.role == "control"
                else row.lower_leg_ci_lower >= 0.92
            )
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own non-H1 endpoint"
            )
        for row in ssw.loc[ssw["property"] == "witness"].itertuples():
            assert bool(row.passed) is bool(row.coverage_ci_upper < 0.50), (
                f"{row.cell} publishes passed={row.passed} against its own witness ceiling"
            )

        # ``variable-importance`` (X125): restated from the declaration in the study module's
        # docstring.  The level is the cell's ``alpha`` token and the margin the study's DELTA.
        fwer = published.loc[published["property"].isin({"fwer_calibration", "family_wise_error"})]
        if not fwer.empty:
            delta = study.runner().DELTA
            for row in fwer.itertuples():
                level = int(re.search(r"__alpha(\d+)", str(row.cell)).group(1)) / 100
                ceiling = level * (1 + delta)
                if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                    expected = True
                elif row.role == "control":
                    expected = row.rejection_ci_lower > ceiling
                elif row.property == "fwer_calibration":
                    expected = (
                        level * (1 - delta) <= row.rejection_ci_lower
                        and row.rejection_ci_upper <= ceiling
                    )
                else:
                    expected = row.rejection_ci_upper <= ceiling
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own FWER interval "
                    f"{row.rejection_ci_lower} to {row.rejection_ci_upper}"
                )

        # ``mtp-policy-variance``: restated from the declaration in the driver's docstring
        # rather than read from the properties module.  The clause reads the 99% SE-ratio
        # interval: its lower end below 0.93 is red-narrow and above 1.25 red-wide, and the
        # five-node price rows also need a coverage upper bound that reaches 0.95.
        policy = published.loc[
            published["property"].isin({"policy_variance", "policy_calibration"})
        ]
        for row in policy.itertuples():
            kind = str(row.cell).rsplit("__", 1)[-1]
            if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                expected = True
            elif kind == "option":
                expected = (
                    bool(row.bias_equivalent)
                    and row.coverage_ci_lower >= study.margins.coverage_floor
                    and 0.93 <= row.se_ratio_ci_lower <= 1.25
                    and (
                        not str(row.cell).startswith(("pricing_ltmle_tau5", "pricing_sdr_tau5"))
                        or row.coverage_ci_upper >= 0.95
                    )
                )
                reading = "conservative" if row.se_ratio_ci_upper > 1.07 else "calibrated"
                assert not expected or row.reading == reading, (
                    f"{row.cell} reads {row.reading!r} against its SE-ratio interval"
                )
            elif kind == "wald":
                expected = row.coverage_ci_upper < 0.95
            elif kind == "coverage_floor_control":
                expected = row.coverage_ci_upper < 0.90
            elif kind == "inflated_se_control":
                expected = row.se_ratio_ci_lower > 1.25
            else:
                assert kind in ("shrunken_se_control", "noise_control"), row.cell
                expected = row.se_ratio_ci_upper < 0.93
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own clause"
            )

        # ``boundary-node-ltmle``: restated from the declaration in the driver's docstring.
        # The control's clauses are statements about its own firing draws, read against the
        # paired arms, and the readings they rest on are columns of the control's own row.
        boundary = published.loc[published["property"] == "boundary_node"]
        if not boundary.empty:
            module = study.properties()
            for row in boundary.itertuples():
                if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                    expected = True
                elif row.role == "control":
                    expected = (
                        row.mcnemar_lower > 0.0
                        and row.oracle_gain_lower >= module.ORACLE_GAIN_MARGIN
                    )
                else:
                    expected = bool(row.bias_equivalent)
                    if row.cell in module.FIRING_CELLS:
                        expected = expected and row.firing_ci_lower >= module.FIRING_FLOOR
                    if row.cell in module.ZERO_CELLS:
                        expected = expected and row.coverage_ci_lower >= module.ZERO_FLOOR
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own clause"
                )

        # ``few-cluster-fold-variance``: restated from the declaration in ``regenerate.py``. A
        # positive row passes the shown band, G1 and the variance-ratio lower end; a deflated
        # control fails that rule; the IID control's median upper end sits below 0.95.
        fold = published.loc[published["property"] == "fold_variance_calibration"]
        if not fold.empty:
            for row in fold.itertuples():
                rule = (
                    row.shown_ci_lower >= 0.92
                    and row.shown_ci_upper <= 0.98
                    and row.all_draw_ci_lower >= 0.90
                    and row.variance_ratio_ci_lower >= 0.93**2
                )
                arm = str(row.cell).rsplit("__", 1)[1]
                if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                    expected = True
                elif arm.endswith("deflated_control"):
                    expected = not rule
                elif arm == "iid_t_control":
                    expected = row.paired_median_ci_upper < 0.95
                else:
                    expected = rule
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own clause"
                )

        # ``replicate-weight-tmle``: restated from ``CONTROLS`` and the gates in the study
        # module. No arm is reporting-only, so G0 reads the band on every positive.
        replicate = published.loc[published["property"] == "replicate_variance"]
        if not replicate.empty:
            declared = study.runner()
            margins = study.margins
            low, high = margins.calibration_se_ratio
            for row in replicate.itertuples():
                arm = str(row.cell).split("__", 1)[1]
                if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                    expected = True
                elif row.role == "control" and arm == declared.UNWEIGHTED_ARM:
                    floor = 2.0 * row.bias_margin
                    expected = row.bias_ci_lower >= floor or row.bias_ci_upper <= -floor
                elif row.role == "control":
                    _, side, threshold = declared.CONTROLS[arm]
                    expected = {
                        "below": row.paired_se_ratio_ci_upper < threshold,
                        "at_least": row.paired_se_ratio_ci_lower >= threshold,
                        "above": row.paired_se_ratio_ci_lower > threshold,
                    }[side]
                else:
                    assert str(row.cell) not in declared.G0_REPORTING_ONLY, row.cell
                    expected = (
                        low <= row.se_ratio_ci_lower
                        and row.se_ratio_ci_upper <= high
                        and row.coverage_ci_lower >= margins.coverage_floor
                        and bool(row.bias_equivalent)
                    )
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own clause"
                )

        # ``mtp-density-tails``: restated from the declaration in ``regenerate.py``. A gated
        # ``ic_gap`` row at 2,000 reads its median against the law's bound, and at 20,000 its
        # largest gap against the law's bound and its median over the 2,000 median against the
        # fall; each control fails its one named clause. The cluster rows read their warned
        # draws against the floor on C and the ceiling on G and T.
        gaps = published.loc[published["property"] == "ic_gap"]
        if not gaps.empty:
            module = study.properties()
            for row in gaps.itertuples():
                law_name = str(row.cell).split("__", 1)[0]
                clauses = {
                    "small": row.median_gap <= module.GAP_BOUND_SMALL.get(law_name, np.nan),
                    "large": row.max_gap <= module.GAP_BOUND_LARGE.get(law_name, np.nan),
                    "fall": row.gap_fall <= module.GAP_FALL,
                }
                if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                    expected = True
                elif row.role == "control":
                    expected = not clauses[module.GAP_CONTROLS[str(row.cell)]]
                elif str(row.cell).endswith("n_2000"):
                    expected = clauses["small"]
                else:
                    expected = clauses["large"] and clauses["fall"]
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own clause"
                )
        clusters = published.loc[published["property"] == "cluster_warning"]
        if not clusters.empty:
            module = study.properties()
            floor, ceiling = module.CLUSTER_C_FLOOR, module.CLUSTER_GT_CEILING
            expectations = {
                "C__n_20000": lambda warned: warned >= floor,
                "GT__pooled": lambda warned: warned <= ceiling,
                "C__gap_disabled_control": lambda warned: warned < floor,
                "GT__eager_control": lambda warned: warned > ceiling,
            }
            for row in clusters.itertuples():
                expected = expectations[str(row.cell)](row.warned_draws)
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own clause"
                )
        # ``few-cluster-floor-tmle`` part (c), restated from the declaration in ``regenerate.py``.
        # A candidate row's own verdict holds unless its cell's draws exceed the failure bound
        # (``property-failure-accounting.csv``); the paired gain against (A) is the joint
        # clause in ``property_passed``. A pooled row passes when its gain's lower end lies
        # above the pooled margin.
        candidate = published.loc[published["property"] == "few_cluster_candidate"]
        if not candidate.empty:
            accounting = _property_accounting(study)
            exceeded = set(
                accounting.loc[
                    (accounting["property"] == "few_cluster_candidate")
                    & (accounting["reason"] == property_failures.BOUND_EXCEEDED),
                    "cell",
                ].astype(str)
            )
            for row in candidate.itertuples():
                assert bool(row.passed) is (str(row.cell) not in exceeded), (
                    f"{row.cell} publishes passed={row.passed} against its own clause"
                )
        pooled = published.loc[published["property"] == "few_cluster_candidate_pooled"]
        for row in pooled.itertuples():
            margin = study.properties().floor.POOLED_MARGIN
            assert bool(row.passed) is bool(row.coverage_gain_ci_lower > margin), (
                f"{row.cell} publishes passed={row.passed} against its pooled gain"
            )

        correction = published.loc[published["property"] == "correction_necessity"]
        if not correction.empty:
            properties = study.properties()
            initial_rows = correction.loc[
                correction["cell"].str.endswith("__initial_score_control")
            ]
            for row in correction.itertuples():
                if initial_rows.empty:
                    # A study with no initial-score arm states the bias claim in both
                    # directions: a positive row inside the margin, a control outside it.
                    expected = (
                        _with_alternative(row, row.bias_discriminated)
                        if row.role == "control"
                        else row.bias_equivalent
                    )
                else:
                    initial = initial_rows.iloc[0]
                    expected = (
                        row.bias_ci_upper
                        <= properties.CORRECTION_SCORE_RATIO * initial.bias_ci_lower
                        if row.cell.endswith("__closed_score")
                        else row.bias_ci_lower >= properties.UNCORRECTED_SCORE_FLOOR
                    )
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its correction-score endpoint"
                )

        necessity = published.loc[published["property"] == "selector_necessity"]
        if not necessity.empty:
            # The RMSE comparison belongs to neither row, so it is the one thing both share.
            assert necessity["property_passed"].nunique() == 1
            assert bool(necessity["property_passed"].iloc[0]) is bool(
                necessity["passed"].all()
                and necessity["rmse_ratio"].iloc[0] <= study.properties().SELECTOR_RMSE_RATIO
            )

        targeting = published.loc[
            published["property"].isin({"targeting_necessity", "stratum_targeting_necessity"})
            & ~published["property"].isin(list(study.bias_row_families))
        ]
        if not targeting.empty:
            # The displacement is a statement about the *pair* -- how far the fluctuation moved
            # the estimate -- so like the selector's RMSE ratio it belongs to neither row and
            # is the one thing both carry.  Without it, an estimator whose targeting step did
            # nothing would pass: the untargeted arm would sit on the truth beside the targeted
            # one, and both rows' own bias endpoints would be satisfied.
            assert targeting["property_passed"].nunique() == 1
            assert bool(targeting["property_passed"].iloc[0]) is bool(
                targeting["passed"].all()
                and _alternatives_hold(targeting)
                and targeting[_displacement_column(study)].iloc[0] >= targeting_displacement(study)
            )

        # The same joint clause for the learned-rule fold-locality pair: the mutation that
        # learns each fold's rule on its own validation rows must move the error by the
        # declared number of the positive arm's error SDs.
        locality = published.loc[published["property"] == "fold_locality"]
        if not locality.empty:
            assert locality["property_passed"].nunique() == 1
            assert bool(locality["property_passed"].iloc[0]) is bool(
                locality["passed"].all()
                and locality["fold_locality_displacement"].iloc[0]
                >= study.properties().FOLD_LOCALITY_DISPLACEMENT
            )

        missingness = published.loc[published["property"] == "missingness_necessity"]
        if not missingness.empty:
            assert missingness["property_passed"].nunique() == 1
            assert bool(missingness["property_passed"].iloc[0]) is bool(
                missingness["passed"].all()
                and missingness["missingness_displacement"].iloc[0]
                >= study.properties().MISSINGNESS_DISPLACEMENT
            )

        mask = published.loc[published["property"] == "response_mask_necessity"]
        if not mask.empty:
            assert mask["property_passed"].nunique() == 1
            assert bool(mask["property_passed"].iloc[0]) is bool(
                mask["passed"].all()
                and mask["response_mask_displacement"].iloc[0]
                >= study.properties().RESPONSE_MASK_DISPLACEMENT
            )

        projection = published.loc[published["property"] == "projection_necessity"]
        if not projection.empty:
            assert projection["property_passed"].nunique() == 1
            assert bool(projection["property_passed"].iloc[0]) is bool(
                projection["passed"].all()
                and projection["projection_displacement"].iloc[0]
                >= study.properties().PROJECTION_DISPLACEMENT
            )

        # One rule, two families.  Each gates on its own declared threshold, which the two
        # studies name apart so that neither reads the other's constant.
        for family, threshold in (
            ("weight_necessity", "WEIGHT_DISPLACEMENT"),
            ("learner_weight_necessity", "LEARNER_WEIGHT_DISPLACEMENT"),
            ("repeated_outcome_necessity", "NECESSITY_DISPLACEMENT"),
            ("outcome_history_necessity", "NECESSITY_DISPLACEMENT"),
            ("full_history_necessity", "NECESSITY_DISPLACEMENT"),
            # The repeated study's reversed-rule control reads its own truth.  The other
            # studies' ``rule_necessity`` families declare no displacement threshold.
            *(
                [("rule_necessity", "NECESSITY_DISPLACEMENT")]
                if study.slug == "longitudinal-repeated-outcome"
                else []
            ),
        ):
            frame = published.loc[published["property"] == family]
            if not frame.empty:
                control = frame.loc[frame["role"] == "control"]
                assert len(control) >= 1
                alternative_ok = _alternatives_hold(control)
                assert alternative_ok
                displacement_column = {
                    "weight_necessity": "weight_displacement",
                    "learner_weight_necessity": "learner_weight_displacement",
                }.get(family, "necessity_displacement")
                if displacement_column not in frame or frame[displacement_column].isna().all():
                    displacement_column = "necessity_displacement"
                assert frame["property_passed"].nunique() == 1
                assert bool(frame["property_passed"].iloc[0]) is bool(
                    frame["passed"].all()
                    and alternative_ok
                    and frame[displacement_column].iloc[0] >= getattr(study.properties(), threshold)
                )

        recursion = published.loc[
            published["property"].isin(
                {"survival_recursion_necessity", "competing_risk_recursion_necessity"}
            )
        ]
        if not recursion.empty:
            # The same shape as targeting above, and needed for the same reason: each row's own
            # bias endpoint is satisfied by a recursion that does nothing, because the
            # survivor-only arm would then be the estimate.  The joint clause is the
            # displacement, and it was ungated when the family arrived -- classifying the family
            # as bias-gated checks the rows and says nothing about the claim over the pair.
            assert recursion["property_passed"].nunique() == 1
            assert bool(recursion["property_passed"].iloc[0]) is bool(
                recursion["passed"].all()
                and recursion["recursion_displacement"].iloc[0]
                >= study.properties().RECURSION_DISPLACEMENT
            )

        design = published.loc[published["property"] == "generated_design"]
        if not design.empty:
            margins = study.margins
            for row in design.itertuples():
                expected = (
                    margins.calibration_se_ratio[0]
                    <= row.se_ratio_ci_lower
                    <= row.se_ratio_ci_upper
                    <= margins.calibration_se_ratio[1]
                    and margins.calibration_coverage[0]
                    <= row.coverage_ci_lower
                    <= row.coverage_ci_upper
                    <= margins.calibration_coverage[1]
                )
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own endpoints"
                )
            assert design["property_passed"].nunique() == 1
            assert bool(design["property_passed"].iloc[0]) is bool(design["passed"].all())

        clustered = published.loc[published["property"] == "clustered_inference"]
        if not clustered.empty:
            margins = study.margins
            for row in clustered.itertuples():
                if row.role == property_verdicts.DIAGNOSTIC_ROLE:
                    # A reported arm states no verdict; the reported-row check above reads it.
                    continue
                if row.role == "positive":
                    expected = (
                        margins.calibration_se_ratio[0]
                        <= row.se_ratio_ci_lower
                        <= row.se_ratio_ci_upper
                        <= margins.calibration_se_ratio[1]
                        and margins.calibration_coverage[0]
                        <= row.coverage_ci_lower
                        <= row.coverage_ci_upper
                        <= margins.calibration_coverage[1]
                    )
                else:
                    expected = (
                        row.se_ratio_ci_upper <= property_verdicts.CLUSTER_ROBUST_CONTROL_SE_CEILING
                    )
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its clustered-inference endpoints"
                )
            # One joint verdict per pair. A study may publish several pairs, each a
            # cluster-robust arm and its IID control named by the same suffix.
            for positive in clustered.loc[clustered["role"] == "positive", "cell"]:
                control = str(positive).replace("cluster_robust", "iid_control", 1)
                pair = clustered.loc[clustered["cell"].isin([positive, control])]
                assert len(pair) == 2, positive
                assert pair["property_passed"].nunique() == 1
                assert bool(pair["property_passed"].iloc[0]) is bool(
                    pair["passed"].all()
                    and pair["coverage_gain_ci_lower"].iloc[0]
                    >= property_verdicts.CLUSTERED_COVERAGE_GAIN
                )

        stability = published.loc[published["property"] == "repeat_stability"]
        if not stability.empty and not repeat_stability_gated(study):
            # ``adaptive-iptw-repeats`` declares the family a diagnostic: each key's two arms
            # share the one paired spread ratio, which states no verdict.
            _check_diagnostic_repeat_stability(stability)
        elif not stability.empty:
            population_sampling_columns = [
                "truth",
                "mean_estimate",
                "bias",
                "bias_se",
                "bias_ci_lower",
                "bias_ci_upper",
                "bias_margin",
                "standardized_bias",
                "bias_equivalent",
                "bias_discriminated",
                "root_n_bias",
                "empirical_se",
                "mean_std_error",
                "se_ratio",
                "se_ratio_ci_lower",
                "se_ratio_ci_upper",
                "coverage",
                "coverage_ci_lower",
                "coverage_ci_upper",
                "rejection_rate",
                "rejection_ci_lower",
                "rejection_ci_upper",
                "nominal_size",
            ]
            assert stability[population_sampling_columns].isna().all().all()
            _check_repeat_stability(study, stability)

        # ``mediation-static`` and ``mediation-incremental``: a robustness positive answers to
        # its bias equivalence, and a control (the untilted ``g`` arm's too) to its
        # discrimination on the side its limit declares.
        signed = published.loc[
            published["property"].isin(["mediation_robustness", "g_targeting_necessity"])
        ]
        for row in signed.itertuples():
            if row.role == "control":
                side = (
                    study.properties().control_side(str(row.cell), str(row.property))
                    if row.property == "g_targeting_necessity"
                    else study.properties().control_side(str(row.cell))
                )
                beyond = (
                    row.bias_ci_lower > row.bias_margin
                    if side > 0
                    else row.bias_ci_upper < -row.bias_margin
                )
                expected = bool(row.bias_discriminated) and bool(beyond)
            else:
                expected = bool(row.bias_equivalent)
            assert bool(row.passed) is expected, (
                f"{row.cell} publishes passed={row.passed} against its own signed endpoint"
            )
        # ``mediation-static``: the shipped arm's coverage interval inside the band, and the
        # mutation arm's outside it and below the shipped coverage.
        witness = published.loc[published["property"] == "submodel_witness"]
        if not witness.empty:
            low, high = study.margins.calibration_coverage
            shipped = float(witness.loc[witness["role"] == "positive", "coverage"].iloc[0])
            for row in witness.itertuples():
                inside = low <= row.coverage_ci_lower and row.coverage_ci_upper <= high
                expected = (
                    inside if row.role == "positive" else not inside and row.coverage < shipped
                )
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own coverage endpoint"
                )
            assert bool(witness["property_passed"].all()) is bool(witness["passed"].all())

        # ``mediation-incremental-slow-g``: a gated rung answers to the lower end of its exact
        # coverage interval against the declared floor; a reading rung states no verdict.
        rungs = published.loc[
            (published["property"] == "slow_g_coverage") & (published["role"] == "positive")
        ]
        for row in rungs.itertuples():
            floor = study.properties().FLOOR
            assert bool(row.passed) is bool(row.coverage_ci_lower >= floor), (
                f"{row.cell} publishes passed={row.passed} against its own coverage floor"
            )

        # ``dose-response-near-floor`` (X290): a gated pair answers to the lower end of its exact
        # coverage interval against the declared floor, and each narrowed control to the upper
        # end against the declared ceiling.
        near_floor = published["property"].isin({"near_floor_binary", "near_floor_gaussian"})
        if near_floor.any():
            declared = study.runner()
            for row in published.loc[near_floor].itertuples():
                expected = (
                    row.coverage_ci_upper < declared.CONTROL_CEILING
                    if row.role == "control"
                    else row.coverage_ci_lower >= declared.COVERAGE_FLOOR
                )
                assert bool(row.passed) is bool(expected), (
                    f"{row.cell} publishes passed={row.passed} against its own coverage endpoint"
                )

        overfitting = published.loc[published["property"] == "crossfit_overfitting"]
        if overfitting.empty:
            pytest.skip("study declares no cross-fit overfitting cells")
        margins = study.margins
        for row in overfitting.itertuples():
            if row.role == "control":
                expected = row.se_ratio_ci_upper <= property_verdicts.OVERFIT_SE_CONTROL_CEILING
            else:
                expected = (
                    row.se_ratio_ci_lower >= property_verdicts.OVERFIT_SE_FLOOR
                    and row.se_ratio_ci_upper <= margins.se_ratio_sanity[1]
                )
            assert bool(row.passed) is bool(expected), (
                f"{row.cell} publishes passed={row.passed} against its own endpoints"
            )
        # The paired clause belongs to neither row, so it is the one thing both share.
        assert overfitting["property_passed"].nunique() == 1
        assert bool(overfitting["property_passed"].iloc[0]) is bool(
            overfitting["passed"].all()
            and overfitting["coverage_gain_ci_lower"].iloc[0]
            >= property_verdicts.OVERFIT_COVERAGE_GAIN
        )


def _with_alternative(row: Any, endpoint: Any) -> bool:
    """A control's discrimination endpoint, ANDed with its alternative-target verdict if any.

    A control that also answers to an exact limit passes only when its bias interval clears
    the margin around the truth **and** lies inside the margin around that limit.  A family
    with no alternative target leaves the ``alternative_bias_equivalent`` column empty.
    """
    alternative = getattr(row, "alternative_bias_equivalent", None)
    if alternative is None or pd.isna(alternative):
        return bool(endpoint)
    return bool(endpoint) and bool(alternative)


def _displacement_column(study: StudyRecord) -> str:
    """The summary column a study publishes its targeting-necessity displacement in.

    A study that declares its family as a :class:`property_verdicts.Necessity` names the
    column there (``adaptive-iptw`` writes ``untargeted_displacement``); the others write
    ``targeting_displacement``.
    """
    for declared in vars(study.properties()).values():
        if isinstance(declared, property_verdicts.Necessity) and declared.family in {
            "targeting_necessity",
            "stratum_targeting_necessity",
        }:
            return declared.column
    return "targeting_displacement"


def _alternatives_hold(frame: pd.DataFrame) -> bool:
    """Whether every control row that declares an alternative target recovers it."""
    if "alternative_bias_equivalent" not in frame:
        return True
    declared = frame["alternative_bias_equivalent"].dropna()
    return bool(declared.astype(bool).all())


#: Property families whose per-row verdict is the bias claim read in both directions: a
#: positive row's equivalence interval inside the margin, a control's outside it.
BIAS_GATED_PROPERTIES = frozenset(
    {
        # The bias of the calibration cells, read apart from their intervals
        # (``composite-tmle-targets``).
        "target_bias",
        # ``in-sample-design-width``: a rule scored on its own rows, biased upward.
        "learned_rule_bias",
        # R1 ``riesz_tmle`` union-model bias: a positive inside the margin, a both-wrong control
        # wholly outside it. ``riesz-direct``'s ``ladder_bias`` holds positives only.
        "union_bias",
        "regimen_bias",
        "ladder_bias",
        "categorical_probability_necessity",
        "mechanism_requirement",
        "cap_necessity",
        "density_necessity",
        "learner_weight_necessity",
        "missingness_necessity",
        # X82 SG: the O1 bound with the masked sigma^2 inside the margin, the bound with the
        # observed-rows sigma^2 outside it.
        "response_mask_necessity",
        # X11 (n2): each learned-rule limit end with its scale inside the margin, and the same
        # end with a planted scale defect (a share, mask, comparator or upper scale) outside it.
        "rule_bound_necessity",
        # X16's three-arm pair: the positive cell's bias inside the margin, the control's
        # outside it.
        "multi_arm",
        "selector_necessity",
        "competing_risk_recursion_necessity",
        "survival_recursion_necessity",
        "targeting_necessity",
        "stratum_targeting_necessity",
        "treatment_complete_case",
        "fold_locality",
        "weight_necessity",
        "policy_necessity",
        "inverse_necessity",
        "preimage_necessity",
        "image_necessity",
        "jacobian_necessity",
        "branch_necessity",
        "atom_necessity",
        "classifier_split",
        # X45's paired NICE and ICE fits: the parametric fit's bias inside the margin, the
        # ICE control's outside it.
        "ice_necessity",
        "projection_necessity",
        "randomizer_projection",
        "ratio_necessity",
        "rule_necessity",
        # The two negative controls of the repeated outcome: each control must also reach
        # its declared alternative target, which the weight-necessity block checks the same way.
        "repeated_outcome_necessity",
        "outcome_history_necessity",
        "full_history_necessity",
        # X44's negative controls: a blip feature left out moves the regimen estimates off the
        # g-formula truth.  A control passes when its bias interval lies beyond the margin on
        # the side of the computed gap, which is the discrimination endpoint read on one side.
        "blip_feature_control",
        # X33's bound necessity: valid bounds keep the bias inside the margin, and bounds that
        # exclude the truth move it beyond the margin.
        "bound_necessity",
        # ``deep-ltmle-stack`` (X94 part D): the stacked and true-mechanism arms' bias rows,
        # positives only, each read on its 99% bias interval inside the margin.
        "standardized_bias",
        # X39: a positive's bias interval inside the margin, a control's outside it, each on
        # its own stream.
        "censoring_necessity",
        # X76's option studies: the trimmed fits' bias inside the margin, the trimmed W-blind
        # control outside it (``option-ratio-trim``); the order-0 control and the blind-mechanism
        # control outside it (``option-markov-order``); the slow outcome rate at n = 16,000
        # outside it (``option-treatment-adjustment``).
        "trim_point",
        "trim_necessity",
        # X80: the same pair on the hazard path (``option-ratio-trim-hazard``).
        "hazard_trim_point",
        "hazard_trim_necessity",
        "order_necessity",
        "order_double_robustness",
        "patience_bias",
        "ordered_late_confounder",
        "ordered_whole_path",
        "instrument_slow_outcome",
        # Fix-16 (``known-mechanism-sample-weights``): the ``"sample"`` positives' bias inside
        # the margin; the ``"target"`` reading and the both-wrong fit outside it.
        "sample_bias",
        "sample_misspecified",
        "tilt_misspecified",
        "target_reading_control",
        "both_misspecified",
        # X7 (``two-phase-tmle``, ``case-control-known-prevalence``): an arm that ignores or
        # misreads the sampling design, its bias interval outside the margin.
        "design_bias",
    }
)

#: Families whose rows answer to other endpoints -- coverage, an SE ratio, a rejection rate,
#: a fitted slope.  Listed rather than inferred so that a family added to a study has to be
#: classified here before its verdicts count.
#: ``small-sample-wald``'s coverage families and the reported and control rows read by the same
#: two legs (the per-row check above restates the rule).
SMALL_SAMPLE_TWO_LEG_PROPERTIES = frozenset(
    {
        "corrected_coverage",
        "diagnosis_bounded",
        "diagnosis_continuous",
        "heldout_coverage",
        "reported",
        "control",
    }
)
ENDPOINT_GATED_PROPERTIES = frozenset(
    {
        "contrast_interval",
        # ``mtp-policy-variance``: an option positive answers to its bias, the coverage floor,
        # the SE-ratio clause and (``tau5``) the nominal clause; each control to its own
        # coverage or SE-ratio ceiling; the reported Wald rows carry the diagnostic role.
        # Checked row by row below.
        "policy_variance",
        "policy_calibration",
        # R1 ``riesz_tmle`` studies: a ``coverage_floor`` row answers to its exact coverage lower
        # bound, and a ``paired_separation`` positive to its absolute-bias upper bound below
        # the pair's threshold, its control to the detection check. Checked row by row in
        # ``test_the_riesz_floor_and_separation_rows_read_their_own_endpoints``.
        "coverage_floor",
        "paired_separation",
        # ``boundary-node-ltmle``: a supplemented row answers to its bias, its firing floor
        # where gated and the zero-cell floor where declared; the paired control to its two
        # clauses on the control's firing draws; the other arms carry the diagnostic role.
        # Checked row by row below.
        "boundary_node",
        # ``few-cluster-fold-variance``: a positive row answers to the shown-coverage band, G1
        # and the variance-ratio lower end; a deflated control must fail that rule; the IID
        # control to its median ratio's upper end. Checked row by row below.
        "fold_variance_calibration",
        # ``replicate-weight-tmle``: a positive row answers to G0 (its SE-ratio interval inside
        # the calibration band), G1 (the all-draw coverage floor) and G2 (bias equivalence); a
        # paired control to its paired SE-ratio interval on its declared side; the bias control
        # to its bias interval beyond twice the margin. Checked row by row below.
        "replicate_variance",
        # ``mtp-density-tails``: an ``ic_gap`` positive answers to its law's gap bounds and the
        # fall, each control to its one named clause; a ``cluster_warning`` row to its warned
        # draws against the C floor or the G and T ceiling. Checked row by row above.
        "ic_gap",
        "cluster_warning",
        # ``few-cluster-floor-tmle`` part (c): a candidate pair's rows each hold their own
        # verdict, lost only when the pair's draws exceed the failure bound; the paired gain is
        # the joint clause. A pooled row answers to its pooled gain's lower end. Checked row by
        # row below.
        "few_cluster_candidate",
        "few_cluster_candidate_pooled",
        # ``small-sample-wald``: each row answers to its own coverage legs, its non-H1 endpoint
        # or its witness ceiling (checked above).  The reported and control rows keep their own
        # reading in ``passed`` with the diagnostic role, so they are never red.
        *SMALL_SAMPLE_TWO_LEG_PROPERTIES,
        "non_h1",
        "witness",
        # ``asymmetric-wald``'s owner cells: legs, tails and the paired gain (checked above).
        "owner_coverage",
        # X82 SL: each size row answers to its own rejection count and each power row to its
        # own detection count (checked below against the study's declared thresholds).
        "refuter_size",
        "refuter_power",
        # X106 H: a relative row answers to its own interval of the rate difference, its
        # partner carries the diagnostic role; a mutation row to its count and that interval.
        "refuter_size_relative",
        "refuter_mutation",
        # X131 Part A: each censored PIT size row answers to its own Wilson upper limit, each
        # power or mutation row to its own Wilson lower limit (checked below against the
        # study's declared gates); the D-cell size, blind-spot and "either" rows are readings.
        "censored_pit",
        # X131 Part B: the local test's size, power, mutation and M2 control rows answer to
        # their own Wilson limits (checked below against the study's declared gates); the
        # D-cell other runs, D5 to D7, L1 and "either" rows are readings.
        "censored_pit_local",
        # X131 Part C: the path readings' size, power, mutation and M4 control rows answer to
        # their own Wilson limits (checked below against the study's declared gates); the other
        # clocks of the power cells, LC's unit sums, LF6's censoring clock and L1 are readings.
        "path_calibration",
        # X344: the size, power, control and suspect rows of the wide models answer to their own
        # Wilson limits, as above.
        "calibration_columns",
        # X45's positive cells answer to the calibration rule at one simulated history per
        # unit; its removed-share rows carry the diagnostic role.
        "monte_carlo_accounting",
        # X46's law-I rows answer to the three primary rules (bias, coverage floor and SE-ratio
        # band), and its repeat increment to a ceiling on the paired increment, with a control
        # above the ceiling.  The horizon-1 and horizon-2 increment rows carry the diagnostic
        # role and state no verdict.
        "ipsi_primary",
        "repeat_increment",
        "clustered_inference",
        "crossfit_overfitting",
        "corrected_mar_inference",
        # Positive cells answer to the coverage floor, controls to a coverage ceiling.
        "estimand_weighting",
        # A t-reference positive arm answers to coverage and bias, its IID control to an SE
        # ratio; the normal-reference arm carries the diagnostic role and states no verdict.
        "few_cluster_reference",
        "correction_necessity",
        # Deliberately *not* bias-gated, though its cells carry a bias.  Its ladder rungs
        # answer to coverage and its rate rows to a fitted slope, because the level claim
        # about the bias is ``double_robustness``'s and repeating it at three more sizes
        # would publish one red cell four times without adding a statement.
        "double_robust_contraction",
        # Bias in both directions *and* the union-model SE screen, so it is no longer the
        # one-endpoint family this list's siblings are.  Listing it as bias-gated is what let
        # a control with a reported error 87.6 times its empirical spread publish a pass: the
        # gate asserted ``passed == bias_discriminated`` exactly, so the framework held the
        # gap in place rather than merely missing it.
        "double_robustness",
        "cde_robustness",
        "mar_robustness",
        "robustness_contract",
        "generated_design",
        "interval_calibration",
        # X11 PR G (``learned-rule-contrast``): a positive answers to its bias leg and a
        # coverage floor with no SE gate, a control to a coverage ceiling; each correlation-one
        # contrast to a coverage ceiling.
        "conservative_coverage",
        "contrast_covariance",
        # X11 PR I (``learned-rule-optimal-value``): a control whose learner's limit rule is not
        # the optimal rule answers to a coverage ceiling on the optimal value.
        "optimal_target_control",
        # X11 (f3) (``learned-rule-optimal-compositions``): the weighted fit read against the
        # unweighted optimal value and against the weighted value of the unweighted rule, each a
        # control that answers to a coverage ceiling.
        "weighted_target_control",
        # Calibration families with no efficiency claim: the positive arm answers to the
        # SE-ratio and coverage bands, each control to an SE-ratio interval below the band.
        # Checked row by row below.
        "clustered_calibration",
        "weighted_calibration",
        # Two-size absolute-bias bounds, exact-ratio patterns and two bias-floor controls,
        # all on the union-model SE screen; recomputed from the rows by the summary test.
        "sequential_double_robustness",
        "natural_course_identity",
        # The composite TMLE's cells: bias inside the margin, a coverage floor and an SE band.
        "ordinary_targeting",
        # The same three endpoints on a declared mechanism; its control answers to bias
        # discrimination.  Checked row by row below.
        "known_mechanism_accuracy",
        "known_score_accuracy",
        # The paired spread ratio of two forms: a positive's 99% upper bound below the
        # boundary, a control's at or above it.  Checked row by row below.
        "efficiency_gain",
        # A percentile bootstrap interval, gated on its coverage floor alone.
        "bootstrap_coverage",
        "power",
        # ``variable-importance`` (X125): the family-wise error rate's Clopper-Pearson
        # interval, inside the band under a complete null, at or below the ceiling with
        # signals present, and wholly above the ceiling for a control.  Checked row by row
        # below.
        "fwer_calibration",
        "family_wise_error",
        "repeat_stability",
        "root_n_and_efficiency",
        "root_n_rate",
        # Joint coverage of a band over several estimands.  The rows carry a max-t statistic
        # rather than an estimate, so the family is gated on coverage alone.
        "simultaneous_coverage",
        "static_reduction",
        "treatment_score_necessity",
        "type_i_error",
        property_verdicts.WARNING_RATE_FAMILY,
        # The full curve answers to the efficiency band and the curve without the mechanism
        # term to an SE ratio below the calibration band.  Checked row by row below.
        "mechanism_term_necessity",
        # Absolute bias at two sizes (the ``X4-plan.md`` 6.8 rule), beside a diagnostic cell.
        # Checked row by row below.
        "single_robustness",
        # Fix-6's stratified ladder: level rows answer to their SE-ratio interval, rate rows to
        # the reading of their slope interval, control rungs state no verdict.  Checked row by
        # row below.
        "stratified_contraction",
        # X43's softmax update: a positive cell answers to bias equivalence and the efficiency
        # band of its SE ratio, the outcome-only control to a bias interval wholly above zero
        # and beyond the margin.  Checked row by row below.
        "mechanism_targeting",
        # Four rules keyed by the cell's last segment: a conservative SE ratio, accuracy, a
        # one-sided bias control and a growth control.  Checked row by row below.
        property_verdicts.ONE_WRONG_FAMILY,
        # A declared-red control that answers to the calibration SE-ratio and coverage bands
        # of a positive cell, so its expected failure is the positive rule's.
        "misspecification_control",
        # Diagnostic-role SE readings whose powered cells answer to an SE-ratio interval
        # outside the calibration band on a predicted side; the other cells report.
        "first_node_se",
        "fixed_mechanism_se",
        # The SE of a clustered fit made without its cluster column, which must leave the band
        # from below.
        "unclustered_se",
        # ``structural-nested-mean-repeated``: an ``indep`` control (a collapsed split variance)
        # answers to its own SE-ratio interval lying wholly below the calibration band; the
        # ``draw0`` and ``nospread`` readings carry the diagnostic role and state no verdict.
        # Checked row by row below.
        "split_variance_witness",
        # X33's binding witness: the iterated-mean cell answers to two share floors, and the
        # hazard cell carries the diagnostic role and states no verdict.  ``isotonic-binding``
        # names its binding share the same, and its material-move share beside it; each answers
        # to the lower limit of its share's exact interval.
        "binding_witness",
        "material_move",
        # X21's bias rows of AdaptiveIPTW: a positive row's standardized bias inside the
        # margin, a control's outside it.  The ladder rows read the same equivalence endpoint.
        "bias",
        "root_n_points",
        # P1 part (b), the EP studies: a log ISE ratio against its declared margin, a
        # calibration slope against its band and a sign share against its floor.  Checked row
        # by row below.
        "oracle_comparison",
        "calibration",
        "risk_comparison",
        # X76 (a), the stopping-rule studies: a witness row's share of draws whose residual
        # reaches 0.01 SE against its floor, and the necessity pair's plain interval below a
        # ceiling and widened interval above a floor.  Checked row by row below.
        "residual_witness",
        # X130 Part A: the ladder's separation and scaled-SE identity, and the drift check's
        # agreement with the study code.  Checked row by row below.
        "learner_ladder",
        "learner_drift_tuning",
        # X130 Part B: the dose study's level, detection and separation rules and their
        # gated-to-fail controls.  Checked row by row below.
        "dose_oracle",
        "dose_coverage",
        "dose_balance",
        "dose_ladder",
        # X130 Part D: the families study's level, detection, guard and separation rules and
        # their gated-to-fail controls.  Checked row by row below.
        "families_oracle",
        "families_history",
        "families_ladder",
        # X130 A3: the reassignment study's false-alarm, detection, keep and SE-ratio rules and
        # its gated-to-fail controls.  Checked row by row below.
        "reassignment_rules",
        # X132 Part A: the inverse-weight calibration and balance-band study's size, false
        # finding, detection and SE-scale gates and its gated-to-fail controls.  Checked row
        # by row below.
        "inverse_weight",
        "balance",
        # X130 Part C: the longitudinal study's level, cap, detection and separation rules and
        # their gated-to-fail controls.  Checked row by row below.
        "longitudinal_history",
        "longitudinal_history_oracle",
        "longitudinal_slope",
        "longitudinal_density",
        "longitudinal_balance",
        "longitudinal_coverage_oracle",
        "longitudinal_balance_oracle",
        "longitudinal_ladder",
        "residual_necessity",
        # X76 (c), the patience study: a stop share or a share of models without W1 against
        # its floor, and the paired greedy difference against 0.25 whole-path SDs.
        "patience_witness",
        "late_confounder_stop",
        "greedy_late_confounder",
        # ``in-sample-design-width`` (X237): an SE ratio below each control's ceiling, and
        # shares of labels above their floors.  Checked row by row below.
        "narrow_past_limit",
        "label_supported",
        "inside_limit",
        "names_width",
        "early_horizon",
        # ``ovb-limit-default-level`` (X321): one-sided coverage of a limit at each level against
        # its own band, floor or control side.  Checked row by row above.
        "default_level_coverage",
        "upper_level_coverage",
        "level_control",
        "wide_level_control",
        # ``ovb-limit-plain`` (X326): the same families, and the limit of an older rule.
        "moved_logit_control",
        # ``mediation-static``: a robustness control read on its declared side, and the
        # two-arm coverage witness of the submodel.  Checked row by row above.
        "mediation_robustness",
        "submodel_witness",
        # ``mediation-incremental``: the untilted ``g`` control read on its declared side;
        # ``mediation-incremental-slow-g``: a gated rung against its coverage floor.  Checked
        # row by row above.
        "g_targeting_necessity",
        "slow_g_coverage",
        # ``msm-cumulative-bound`` (X338): the same rule on its own family. Checked above.
        "msm_cumulative_bound",
        # ``cumulative-bound-omission`` (X340): a positive cell answers to each declared gate of its
        # arm, recomputed from the committed rows. Checked row by row above.
        "cumulative_bound_omission",
        # ``cumulative-bound-rate`` (X164-F5): a positive cell answers to every declared gate
        # that reads it (the absolute and paired-relative lines, the controls, the
        # near-violation floor, the identity and the trigger reconstruction), recomputed from
        # the committed rows. Checked row by row above.
        "cumulative_bound_rate",
        # ``snmm-near-floor`` (X231): a gated or control cell answers to every declared gate that
        # decides it, recomputed from the committed rows. Checked row by row above.
        "near_floor_calibration",
        # ``snmm-clustered-thin`` (X318): the same rule on its own family. Checked above.
        "clustered_thin_calibration",
        # ``snmm-few-rows`` (X327): the same rule on its own family. Checked above.
        "few_rows_calibration",
        # ``clustered-arm-reference`` (X313): the same rule on its own family. Checked above.
        "clustered_arm_calibration",
        # ``projection-thin-cells`` (X319): the same rule on its own family. Checked above.
        "thin_projection_calibration",
        # ``outcome-floor-targeting`` (X337): the same rule on its own family. Checked above.
        "outcome_floor",
        # ``thin-node-supplement`` (X353): the same rule on its own family. Checked above.
        "thin_node_supplement",
        # ``replicate-thin-projections`` (X336): the same rule on its own family. Checked above.
        "replicate_projection_calibration",
        # ``working-model-few-events`` (X343): the same rule on its two families. Checked above.
        "silent_outcome_rule",
        "thin_hazard_calibration",
        # ``dose-response-near-floor`` (X290): a gated pair against its coverage floor and a
        # narrowed control against its ceiling.  Checked row by row above.
        "near_floor_binary",
        "near_floor_gaussian",
    }
)

#: Gated families that read one stream on purpose, by study.  A witness of this kind checks a
#: premise of the other family on the draws that family measured, so independent draws would
#: not test that premise.  ``survival-node-bounds``: the binding witness shows that the bounds
#: bind on the draws of the calibration cells, so the calibration cells measure a bounded fit.
SAME_DRAW_FAMILIES = {
    # ``composite-tmle-targets`` (X239): the bias cells read the point estimates of the
    # calibration fits. The calibration verdict reads the interval and no bias, and a target is
    # declared only when both verdicts pass, so the shared draws make no claim easier.
    "composite-tmle-targets": (frozenset({"interval_calibration", "target_bias"}),),
    # ``deep-ltmle-stack`` (X94 part D): the bias rows repeat the calibration rows' estimates
    # on the same fits. The calibration verdict reads the interval and the bias verdict the
    # point estimate, and no claim reads two verdicts jointly.
    "deep-ltmle-stack": (frozenset({"interval_calibration", "standardized_bias"}),),
    # ``blip-projection`` (X99, plan 5.3): each D-* scene's fit is read once per coefficient,
    # as a robustness row where the both-wrong limit misses the truth by at least 0.3 SD and as
    # a bias row where it does not. The two families read different coefficients of one fit,
    # and no claim reads two verdicts jointly.
    "blip-projection": (frozenset({"bias", "double_robustness"}),),
    # ``hazard-multinode`` (design review a, F9): the power cell reads the rejection of zero on
    # the ``base`` calibration fits, and the necessity pair compares the targeted contrast with
    # the plug-in of the initial hazards of the ``base`` ``mechanism_correct`` robustness fits,
    # as ``hazard-time-varying``'s does.  No claim reads two verdicts jointly.
    "hazard-multinode": (
        frozenset({"interval_calibration", "power"}),
        frozenset({"double_robustness", "targeting_necessity"}),
    ),
    # ``hazard-time-varying`` (design review b1, f11a): the power cell reads the rejection of
    # zero on the ``one_cause`` calibration fits, and the necessity pair compares the targeted
    # contrast with the untargeted backward plug-in of the ``one_cause`` ``mechanism_correct``
    # robustness fits, as ``adaptive-iptw``'s does.  No claim reads two verdicts jointly.
    "hazard-time-varying": (
        frozenset({"interval_calibration", "power"}),
        frozenset({"double_robustness", "targeting_necessity"}),
    ),
    # ``hazard-time-varying-multinode`` (X70 (b2)): the same pairs as ``hazard-time-varying``,
    # on the ``multinode`` calibration fits and the ``multinode`` ``mechanism_correct``
    # robustness fits.
    "hazard-time-varying-multinode": (
        frozenset({"interval_calibration", "power"}),
        frozenset({"double_robustness", "targeting_necessity"}),
    ),
    "survival-node-bounds": (frozenset({"binding_witness", "interval_calibration"}),),
    # ``variable-importance`` (X125, design section 7): one property sample of a law is one
    # ``rank_exposures`` run, whose adjusted p-values every family reads. The FWER of a
    # complete null and its controls, the FWER and the power of a mixed law, and the
    # calibration rows beside them are separate claims on the same joint fit by design: the
    # step-down's claim is about the run's rows together. No clause reads two verdicts jointly.
    "variable-importance": (
        frozenset({"family_wise_error", "fwer_calibration"}),
        frozenset({"family_wise_error", "power"}),
        frozenset({"family_wise_error", "interval_calibration", "power"}),
    ),
    # X54 part (c): each ``few_cluster_candidate`` pair refits a candidate interval on the draws
    # of the ``few_cluster_reference`` cell at that count and files (A)'s copy beside it, so the
    # paired coverage gain compares the two on the same draws. The floor verdicts read the
    # reference family alone, and the part (c) decision reads the pairs.
    "few-cluster-floor-tmle": (frozenset({"few_cluster_candidate", "few_cluster_reference"}),),
    "few-cluster-floor-cross-fitted-ltmle": (
        frozenset({"few_cluster_candidate", "few_cluster_reference"}),
    ),
    # X54 part (j): the same pairing, on ``few-cluster-floor-stacked``'s reference cells.
    "few-cluster-floor-stacked": (frozenset({"few_cluster_candidate", "few_cluster_reference"}),),
    # ``adaptive-iptw``: the known-mechanism scenes host a calibration cell and a bias cell on
    # one set of fits, and a necessity row compares the targeted arm with the untargeted arm of
    # the fit that the bias row reads.
    "adaptive-iptw": (
        frozenset({"bias", "interval_calibration"}),
        frozenset({"bias", "targeting_necessity"}),
    ),
    # ``adaptive-iptw-regime-missing-crossfit`` (X81 (b)): the ``rm_crossfit`` scene fits the
    # saturated fit (i) and the perturbed fit (ii) on each draw, so the bias rows of fit (i) and
    # the necessity pair of fit (ii) read the same draws. The necessity pair compares the
    # targeted and untargeted arms of fit (ii) alone; no clause reads the two families jointly.
    "adaptive-iptw-regime-missing-crossfit": (frozenset({"bias", "targeting_necessity"}),),
    # ``option-ratio-trim``: every fit reads one draw of law LE per replicate, so the trimmed
    # and untrimmed fits differ on the same data in the setting alone.  The necessity pair
    # shows that trimming leaves a remainder that double robustness otherwise removes, on the
    # draws whose correct-outcome fits the point cells measure.
    "option-ratio-trim": (frozenset({"trim_necessity", "trim_point"}),),
    # ``option-ratio-trim-hazard`` (X80): every fit reads one draw of law LH per replicate, for
    # the same reason.
    "option-ratio-trim-hazard": (frozenset({"hazard_trim_necessity", "hazard_trim_point"}),),
    # ``refuter-calibration-continuous-survival`` (X101): each subset power cell rescales the
    # subset statistic of one of the first 50 size trials by 1/2 or 2, so it reads the size
    # draws by construction (``trial_readings`` in the study module).  It controls the rule's
    # sensitivity to a misscaled standard error on the very fits whose size the size cell
    # measures, and no claim reads the two verdicts jointly.
    "refuter-calibration-continuous-survival": (frozenset({"refuter_power", "refuter_size"}),),
    # ``isotonic-binding``: the interval at the projected level and the two move shares read one
    # fit per draw of law LG2, so the shares say how often the level the interval is centred at
    # moved on exactly the draws the calibration cell reads.
    "isotonic-binding": (frozenset({"interval_calibration", "binding_witness", "material_move"}),),
    # The stopping-rule studies (X76 (a)): the witness reads the share of draws on which the
    # rule leaves a residual of at least 0.01 SE, on the fits whose widened interval the
    # calibration cell measures, so it shows that those cells measure a binding rule.  On L4 the
    # necessity pair refits the same draws with intercept-only hazards and every threshold
    # times 8.  It shares those draws for convenience, not need: its claim does not read the
    # calibration fits, and no claim reads the two verdicts jointly.  The committed run drew it
    # on the calibration stream, so the exception admits it; the next regeneration gives
    # ``residual_necessity`` its own seed stream and drops it from this set.
    "option-stopping-point": (frozenset({"interval_calibration", "residual_witness"}),),
    "option-stopping-ltmle": (
        frozenset({"interval_calibration", "residual_witness"}),
        frozenset({"interval_calibration", "residual_necessity", "residual_witness"}),
    ),
    # ``option-patience`` (X76 (c)): each law is one stream, fitted once per declared fit, so a
    # patient fit and its whole path differ on the same draw in the counter alone.  On LC1 the
    # stop share shows that the bias cell measures a stopped path; on LC3 the share of ordered
    # fits without W1 explains the ordered control, the whole ordered path is its positive on
    # the same draws, and the greedy cell pairs the greedy fits on those draws.
    "option-patience": (
        frozenset({"patience_bias", "patience_witness"}),
        frozenset(
            {
                "greedy_late_confounder",
                "late_confounder_stop",
                "ordered_late_confounder",
                "ordered_whole_path",
            }
        ),
    ),
    # ``in-sample-design-width`` (X237): the label and the interval of one fit.  The claim is
    # about the pair: a design's calibration reads every draw, and its label cell reads the share
    # of those same draws that the label supports, or whose label names the width.
    "in-sample-design-width": (
        frozenset({"interval_calibration", "inside_limit"}),
        frozenset({"interval_calibration", "inside_limit", "label_supported"}),
        frozenset({"narrow_past_limit", "names_width"}),
        frozenset({"learned_rule_bias", "names_width"}),
    ),
    # Its sibling on few effective clusters (X342), whose label cells carry no verdict.
    "in-sample-design-width-clusters": (frozenset({"interval_calibration", "label_supported"}),),
    # Its sibling on events.
    "in-sample-design-width-events": (
        frozenset({"interval_calibration", "inside_limit", "label_supported"}),
        frozenset({"narrow_past_limit", "names_width"}),
    ),
    # Its longitudinal sibling.
    "in-sample-design-width-longitudinal": (
        frozenset({"interval_calibration", "inside_limit"}),
        frozenset({"interval_calibration", "inside_limit", "label_supported"}),
        frozenset({"narrow_past_limit", "names_width"}),
    ),
    # ``ovb-limit-default-level`` (X321): four levels read off one fit's limit.  The claim is
    # about the limit of that fit, and the paired clause of the 95% rows and the two controls
    # compare levels on the same draws by design.
    "ovb-limit-default-level": (
        frozenset(
            {
                "default_level_coverage",
                "upper_level_coverage",
                "level_control",
                "wide_level_control",
            }
        ),
    ),
    # ``ovb-limit-plain`` (X326): the same four levels, and the 95% limit of the rule before X326
    # on the same draws.
    "ovb-limit-plain": (
        frozenset(
            {
                "default_level_coverage",
                "upper_level_coverage",
                "level_control",
                "wide_level_control",
                "moved_logit_control",
            }
        ),
    ),
    # ``known-mechanism-sample-weights`` (Fix-16): every cell of a size reads one draw stream,
    # the paired design of method-benchmarking.md, so each control's paired difference against
    # its ``sample_misspecified`` partner is a difference on the same draws.  The study declared
    # it (design review m4).
    "known-mechanism-sample-weights": (
        frozenset(
            {"interval_calibration", "sample_bias", "sample_misspecified", "target_reading_control"}
        ),
        frozenset(
            {
                "both_misspecified",
                "interval_calibration",
                "sample_bias",
                "sample_misspecified",
                "target_reading_control",
                "tilt_misspecified",
            }
        ),
    ),
    # ``known-score-att`` (X35): the efficiency gain is the paired spread ratio of the two
    # forms on the calibration draws, so it reads the fits the calibration cells measure by
    # design. The pairing is what makes the ratio's interval narrow enough to gate.
    "known-score-att": (frozenset({"efficiency_gain", "interval_calibration"}),),
    # ``mediation-static``: the necessity pair compares the targeted effects with the plug-in
    # of the ``b3`` robustness fits on the same draws, as ``hazard-multinode``'s does.  No
    # claim reads two verdicts jointly.
    "mediation-static": (frozenset({"mediation_robustness", "targeting_necessity"}),),
    # ``mediation-incremental``: the same necessity pair on the ``b3`` robustness fits, and the
    # ``g`` tilt's control, its readings and the paired displacement on the one ``g1`` stream,
    # since the displacement pairs the two arms on the same fits.  No claim reads two verdicts
    # jointly.
    "mediation-incremental": (
        frozenset({"mediation_robustness", "targeting_necessity"}),
        frozenset({"g_targeting_necessity", "g_targeting_necessity_reading"}),
    ),
}

#: Families that publish numbers and no verdict.  A third list rather than a third entry in
#: one of the two above, because the rule is not "which endpoint decides this row" but
#: "this row decides nothing".  See
#: :data:`~tests.studies.evidence.property_verdicts.FOLD_POLICY_FAMILY` for why a fold
#: policy cannot be gated: every policy it compares but the unstratified reference is
#: refused, so no cell establishes that any of them is valid.
DIAGNOSTIC_PROPERTIES = frozenset(
    {
        # ``blip-projection`` (X99): StructuralNestedMean beside the projection, on law S and
        # on law P0, reported with no verdict.
        "structural_comparison",
        # X11 (n2) (``learned-rule-ovb-limits``): the one-sided coverage of the exact endpoint,
        # the fold-norm gap on two laws outside the gated cells, and the upper-scale control at
        # the reporting cell S9, each reported with no verdict.
        "exact_endpoint_coverage",
        "fold_norm_gap",
        "reporting_necessity",
        # ``variable-importance`` (X125): the false discovery rows of every adjustment, the
        # error of the estimated correlation, and the rows read without adjustment for the
        # other candidates, each reported beside the gated FWER cells.
        "false_discovery",
        "correlation_error",
        "adjustment_witness",
        # ``mtp-policy-variance``: the learned-classifier Wald twin, SDR's default pseudo
        # learner and the option on the large twins at 400 draws, each reported with no verdict.
        "reporting_calibration",
        "sdr_default_pseudo",
        "tail_option",
        property_verdicts.FOLD_POLICY_FAMILY,
        "cluster_aggregation_rule",
        "construction_diagnostic",
        # The repeated outcome's in-sample arms at n = 2,000: few units follow the rule to
        # the last node, so the pilot SE ratio sits below the band (X32 pilot).
        "small_sample_calibration",
        # The repeated IPSI outcome's cross-fitted booster arm: reported, never gated (X32b).
        "booster_calibration",
        "in_sample_agreement",
        "sdr_tmle_agreement",
        "variance_direction",
        # X11 PR C (``learned-rule-learners``): the rule-learner fit at n = 1,000, below its
        # calibration size, reported with its SE ratio, coverage and bias and no verdict.
        "small_sample_diagnostic",
        # X11 PR E1 (``fold-evaluated-strata``): the fold-evaluated and stacked stratified fits
        # on a binary law with few events in one stratum-arm, reported with no verdict.
        "sparse_event_diagnostic",
        # X11 PR E2 (``learned-rule-strata``): the stratified and unstratified learned-rule fits
        # on binary laws with a weak margin at the rule boundary, reported with no verdict.
        "weak_margin_diagnostic",
        # X11 PR F1 (``learned-rule-stacked``): the fold-evaluated report beside the stacked one
        # on the same clustered draws and folds, its bias and the paired error difference
        # reported with no verdict.
        "fold_evaluated_reporting",
        # X11 PR F2 (``learned-rule-in-sample``): the in-sample fit read against the
        # fold-average target of the same draw, and the targeted and untargeted fits of a
        # learner whose rule flips between samples, each reported with no verdict.
        "target_distinction",
        "weak_limit_necessity",
        # X11 PR G (``learned-rule-contrast``): each contrast at the SE it would have if the
        # learned and the known value were independent, reported with no verdict.
        "independent_se_diagnostic",
        # X11 PR H (``learned-rule-arms``): how far the fitted rules over three arms sit from the
        # outcome learner's limit rule, reported with no verdict.
        "rule_margin_diagnostic",
        # X11 PR I (``learned-rule-optimal-value``): the optimal value with an estimated g, and
        # on a law whose blip is zero on 60% of the population, each reported with no verdict.
        "estimated_g_report",
        "exceptional_law_report",
        "censoring_complete_case",
        # X43's one-fold fit of the dropout law, reported with its exact truth and no verdict.
        "in_sample_fit",
        "one_wrong_reported",
        # The isotonic cell's binding share: the projection moved a level or it did not.
        "isotonic_projection",
        # The sequential baselines' plug-in under adaptive learners, reported with no verdict
        # there. ``few-cluster-adaptive-learners`` gates a family of the same name, so
        # :data:`GATED_IN_STUDY` takes it out of this set for that study.
        "adaptive_learners",
        # X21's spread cell: the ratio of the plug-in SE to the empirical SD, reported with the
        # declared reading and no verdict (the interval is withheld for a fitted mechanism).
        "spread",
        # X44's weak-positivity fit of the structural estimator, reported with no verdict.
        "positivity_reporting",
        # X45's parametric g-formula beside ICE, LTMLE or IPSI on the same draws, and its
        # extrapolation share, each reported with no verdict.
        "ice_reported",
        "shared_target",
        "extrapolation_report",
        # X46's first-draw reading and its displacement share, reported with no verdict.
        "single_draw_reading",
        "split_displacement",
        # X70 part (d) (``hazard-msm``): the hazard fit beside the iterated-mean fit of the same
        # working model on the same draws, and the iterated-mean curve's decreasing share, each
        # reported with no verdict.
        "iterated_mean_difference",
        # X70 part (a) (``hazard-multinode``): the one-step walk over regimen curves beside the
        # per-horizon fit of the same regimens on the same draws, reported with no verdict.
        "one_step_walk",
        # P1 part (b), the EP studies: the paired EP-minus-TMLE difference at a fixed basis, the
        # nuisance errors, the oracle Hessian checks and the split-stability readings, each
        # reported with no verdict.
        "diagnostic",
        "nuisance_error",
        "oracle_hessian",
        "stability",
        # X130 Part A: the drift readings and the slow pipeline's direct simulation.
        "learner_drift",
        "learner_slow_status",
        # X130 Part B: the dose study's drift readings and direct simulations.
        "dose_drift",
        "dose_status",
        # X130 Part D: the families study's drift readings, direct simulations and the printed
        # n = 1,000 detection line.
        "families_drift",
        "families_direct",
        "families_history_small",
        # X130 A3: the reassignment study's per-sample readings and entry simulations, which
        # its rules read through ``reassignment_rules``.
        "reassignment_readings",
        # X130 Part C: the longitudinal study's drift readings, direct simulations and unit
        # witnesses at their declared seed counts.
        "longitudinal_drift",
        "longitudinal_direct",
        "longitudinal_witness",
        "reassignment_entries",
        # X33's bounded fits on the parameters the bounds do not gate, and the unbounded fits on
        # the same draws, each reported with no verdict.
        "reported_calibration",
        "unbounded_fit",
        # X39's reporting rows: a support-loss pair and a learned mechanism, each published
        # with its summary statistics and no verdict.
        "support_loss",
        "learned_mechanism",
        # X76's option studies: the readings beside each gated cell, reported with no verdict.
        # The pooled fits beside the per-arm fits (``option-outcome-by-arm``); the 0.99 trims,
        # the untrimmed correct fits and the trimmed share (``option-ratio-trim``); the
        # full-history and order-0 fits (``option-markov-order``); the reference fits, the
        # constructed-error ladder, its fitted slope and the parametric fit
        # (``option-treatment-adjustment``).
        "pooled_outcome",
        # ``composite-tmle-targets`` (X239): one SD added to both arm means, on the calibration
        # draws, reported with no verdict.
        "common_error",
        # X76 (a): the plain interval beside each widened one, the relative fit on the same
        # draws, the threshold-times-1 and relative references of the necessity law, the
        # contrasts of L2, and the step-bounded walk, each reported with no verdict.
        "plain_interval",
        "relative_reference",
        "necessity_reference",
        "contrast_residual",
        "step_bound",
        "trim_reported",
        "hazard_trim_reported",
        "markov_reported",
        "reported_estimate",
        "reported_stop",
        "reported_displacement",
        "instrument_reference",
        "instrument_slow_outcome_ladder",
        "instrument_slow_outcome_rate",
        "instrument_parametric",
        # ``isotonic-binding``: the unprojected and horizon-2 levels, the always regimen and the
        # larger-move law, reported with no verdict.
        "reported_levels",
        "reported_large_move",
        # ``mediation-static``: the robustness cells read without a verdict, and the
        # calibration readings of law S at n = 8000.
        "mediation_robustness_reading",
        "calibration_reading",
        # ``mediation-incremental``: the ``g`` tilt's readings and the paired displacement.
        "g_targeting_necessity_reading",
        # ``in-sample-design-width``: the arm means at the limits, and two ridge penalties.
        "arm_means",
        "penalty_contrast",
        # ``in-sample-design-width-longitudinal``: the narrow twins, and the levels at the limits.
        "twin_ratio",
        "levels",
        # X290: the heavy-tailed, sieve and stratified pairs of the near-floor dose study.
        "near_floor_reported",
        # ``learned-rule-fold-covariance`` (X332): the contrasts of the compositions, and the
        # learners and samples where the interval still misses.
        "composition_contrasts",
        "coverage_limits",
        # ``learned-rule-optimal-regret`` (X331): the compositions, and the laws and learners where
        # the interval can still miss.
        "regret_compositions",
        "regret_limits",
        # ``learned-regimen-fold-covariance`` (X335): the other learners and the rarer arm.
        "limits",
    }
)

#: The gated families of ``learned-regimen-fold-covariance`` (X335), checked row by row above.
LEARNED_REGIMEN_PROPERTIES = frozenset({"primary", "coverage", "controls"})

#: The gated families of ``learned-rule-optimal-regret`` (X331), checked row by row above.
REGRET_PROPERTIES = frozenset({"regret_coverage", "regret_large_sample", "allowance_necessity"})

#: The gated families of ``learned-rule-fold-covariance`` (X332), checked row by row above.
FOLD_COVARIANCE_PROPERTIES = frozenset(
    {
        "settled_calibration",
        "unsettled_coverage",
        "contrast_calls",
        "rule_learner_coverage",
        "composition_coverage",
        "term_necessity",
    }
)


#: A family name that one study reports with no verdict and another gates.  The family of
#: ``few-cluster-adaptive-learners`` shares its name with the sequential baselines' reported
#: family, and its rows answer to the coverage floor, the bias, the variance ratio, the shown
#: coverage, the paired non-inferiority and the IID-control SE ratios.
GATED_IN_STUDY: dict[str, frozenset[str]] = {
    "few-cluster-adaptive-learners": frozenset({"adaptive_learners"}),
}


def _diagnostic_families(slug: str) -> frozenset[str]:
    """The families ``slug`` reports with no verdict."""
    return DIAGNOSTIC_PROPERTIES - GATED_IN_STUDY.get(slug, frozenset())


_SURVIVAL_BAND = "all_reported__simultaneous_band"
_SURVIVAL_CONTROL = "all_reported__pointwise_joint_control"


def _evidence_page(name: str) -> str:
    """One method-evidence page with its line breaks read as spaces."""
    page = ROOT / "docs/technical-reference/method-evidence" / name
    return " ".join(page.read_text(encoding="utf-8").split())


def _survival_pair_counts(
    band: pd.DataFrame, control: pd.DataFrame, requested: int
) -> tuple[int, int, int, int, int]:
    """Both, band only, pointwise only, neither and the signed excess on matched fits."""
    for side, cell, role in (
        (band, _SURVIVAL_BAND, "positive"),
        (control, _SURVIVAL_CONTROL, "control"),
    ):
        assert side.index.is_unique and set(side.index) == set(range(requested))
        assert (side["property"] == "simultaneous_coverage").all()
        assert (side["cell"] == cell).all() and (side["role"] == role).all()
        assert (side["n"] == 2000).all() and (side["requested_replicates"] == requested).all()
        assert (side["failed_replicates"] == 0).all()
        assert side["covered"].isin([0, 1]).all()
        assert np.isfinite(side[["estimate", "std_error"]]).all().all()
        assert (side["covered"] == (side["estimate"] <= side["std_error"])).all()
    pairs = band[["covered"]].join(
        control["covered"].rename("covered_point"), validate="one_to_one"
    )
    b, p = pairs["covered"].astype(bool), pairs["covered_point"].astype(bool)
    band_only, point_only = int((b & ~p).sum()), int((p & ~b).sum())
    return int((b & p).sum()), band_only, point_only, int((~b & ~p).sum()), band_only - point_only


def test_survival_joint_coverage_on_matched_calibration_fits() -> None:
    directory = ROOT / "tests/canonical/ltmle_survival"
    rows = (
        pq.read_table(
            directory / "property-replicates.parquet",
            filters=[
                ("property", "=", "simultaneous_coverage"),
                ("cell", "in", [_SURVIVAL_BAND, _SURVIVAL_CONTROL]),
            ],
        )
        .to_pandas()
        .set_index("replicate")
    )
    band = rows.loc[rows["cell"] == _SURVIVAL_BAND]
    control = rows.loc[rows["cell"] == _SURVIVAL_CONTROL]
    counts = _survival_pair_counts(band, control, 9600)
    assert counts == (6940, 1996, 0, 664, 1996)
    assert (band["estimate"] != control["estimate"].reindex(band.index)).all()
    assert _survival_pair_counts(band, control.sample(frac=1, random_state=21), 9600) == counts

    both, band_only, point_only, _, excess = counts
    summary = pd.read_csv(directory / "properties.csv").set_index(["property", "cell", "role"])
    for cell, role, successes in (
        (_SURVIVAL_BAND, "positive", both + band_only),
        (_SURVIVAL_CONTROL, "control", both + point_only),
    ):
        row = summary.loc[("simultaneous_coverage", cell, role)]
        assert row["coverage"] == pytest.approx(successes / 9600, abs=1e-12)
        interval = clopper_pearson(successes, 9600, confidence_level=0.99)
        assert row["coverage_ci_lower"] == pytest.approx(interval.low, abs=1e-10)
        assert row["coverage_ci_upper"] == pytest.approx(interval.high, abs=1e-10)
    assert round(excess / 9600, 5) == 0.20792

    # The page's paragraph states these counts, rates and intervals.
    page = _evidence_page("ordinary-survival-curve-longitudinal-tmle.md")
    neither = counts[3]
    stated = [
        f"{both:,} fits, the default band alone on {band_only:,}, "
        f"the pointwise intervals alone on {point_only:,} and neither on {neither:,}",
        f"{excess / 9600:.5f}",
    ]
    for successes in (both + band_only, both + point_only):
        interval = clopper_pearson(successes, 9600, confidence_level=0.99)
        stated.append(f"{successes:,}/9,600 ({successes / 9600:.5f})")
        stated.append(f"[{interval.low:.5f}, {interval.high:.5f}]")
    assert [text for text in stated if text not in page] == []

    # Move each maximum with its own cutoff and indicator, preserving destination keys.
    fields = ["estimate", "std_error", "covered"]
    copied = control.copy()
    copied[fields] = band[fields]
    assert _survival_pair_counts(band, copied, 9600) == (8936, 0, 0, 664, 0)
    swapped = band.copy()
    swapped[fields] = control[fields]
    assert _survival_pair_counts(swapped, copied, 9600) == (6940, 0, 1996, 664, -1996)


def test_the_default_band_page_states_how_many_shapes_the_band_passed() -> None:
    rows = pd.read_csv(ROOT / "tests/canonical/default_bands/properties.csv")
    band = rows[
        (rows["property"] == "simultaneous_coverage")
        & rows["cell"].str.endswith("__simultaneous_band")
    ]
    inside = (band["coverage_ci_lower"] >= 0.92) & (band["coverage_ci_upper"] <= 0.98)
    assert f"For {int(inside.sum())} of the {len(band)} shapes" in _evidence_page(
        "default-simultaneous-bands.md"
    )


def test_survival_joint_coverage_pairing_and_scales() -> None:
    # Each control maximum would cover under the band's cutoff. Substituting the
    # band's maximum for the control's also changes the second indicator.
    band = pd.DataFrame(
        {
            "property": "simultaneous_coverage",
            "n": 2000,
            "requested_replicates": 2,
            "failed_replicates": 0,
            "role": "positive",
            "cell": _SURVIVAL_BAND,
            "estimate": [2.3, 2.6],
            "std_error": 2.5,
            "covered": [1, 0],
        }
    )
    control = band.assign(
        role="control", cell=_SURVIVAL_CONTROL, estimate=[2.1, 1.8], std_error=1.96, covered=[0, 1]
    )
    assert _survival_pair_counts(band, control, 2) == (0, 1, 1, 0, 0)
    for corrupt in (
        pd.concat([control, control.iloc[:1]]),
        control.drop(0),
        control.rename(index={0: 2}),
        control.assign(cell=[_SURVIVAL_CONTROL, "curve_always__pointwise_joint_control"]),
        control.assign(covered=[1, 1]),
        control.assign(covered=[0, 2]),
    ):
        with pytest.raises(AssertionError):
            _survival_pair_counts(band, corrupt, 2)


class TestNegativeControls:
    """Corrupt one implementation and leave the other implementation's verdict unchanged."""

    @pytest.fixture
    def cell(self, study: StudyRecord, rows: pd.DataFrame) -> pd.DataFrame:
        performance = pd.read_csv(study.artifact("performance-tests.csv"))
        subject = performance.loc[
            (performance["implementation"] == study.implementation) & performance["passed"]
        ]
        valid = set(zip(subject["scenario"], subject["estimand"], strict=True))
        # The first subject-valid cell of any scenario, so a study whose first scenario is red
        # throughout still hosts the mutations.  A reference that reports a subset has rows only
        # on the paired cells, so the mutated implementation is the reference there.
        paired = study.paired_cells()
        scenario, estimand = next(
            (
                (scenario, name)
                for scenario, names in study.scenarios.items()
                for name in names
                if (scenario, name) in valid
                and (scenario, name) in paired
                and scenario not in study.reported_scenarios
            ),
            (None, None),
        )
        if estimand is None:
            # A reported scenario publishes its numbers with no verdict
            # (``StudyRecord.reported_scenarios``), so no corruption of it has a verdict to move.
            pytest.skip("study publishes no subject-valid gated primary cell for this mutation")
        return rows.loc[(rows["scenario"] == scenario) & (rows["estimand"] == estimand)].copy()

    @staticmethod
    def _shift_bias(frame: pd.DataFrame, mask: pd.Series) -> None:
        spread = float(frame.loc[mask, "inference_estimate"].std(ddof=1))
        frame.loc[mask, "inference_estimate"] += spread

    @staticmethod
    def _lose_coverage(frame: pd.DataFrame, mask: pd.Series) -> None:
        # The column's own zero: one study stores ``covered`` as bool and the rest as int64,
        # and each refuses the other's literal.
        frame.loc[mask, "covered"] = frame["covered"].dtype.type(0)

    @staticmethod
    def _inflate_standard_errors(frame: pd.DataFrame, mask: pd.Series) -> None:
        frame.loc[mask, "std_error"] *= 2.0

    @pytest.mark.parametrize("label", ["bias", "coverage", "standard error"])
    def test_a_corrupted_implementation_fails_alone(
        self, study: StudyRecord, cell: pd.DataFrame, label: str
    ) -> None:
        mutations = {
            "bias": self._shift_bias,
            "coverage": self._lose_coverage,
            "standard error": self._inflate_standard_errors,
        }
        # A point-only cell passes on its bias leg alone (StudyRecord.point_only_scenarios), so
        # its coverage and standard error are published and never gated.
        if label != "bias" and set(cell["scenario"]) <= set(study.point_only_scenarios):
            pytest.skip("a point-only cell gates neither coverage nor the standard error")
        if (
            label == "standard error"
            and tuple(study.margins.se_ratio_sanity) == property_verdicts.UNION_MODEL_SE_BAND
        ):
            # ``mtp-policy-variance``: its truth rows are tail-size twins, declared to pass on
            # bias and the coverage floor under the union-model SE screen, so an inflated SE
            # is not their failure.  The SE calibration of the p4 and atom twins is gated by the
            # study's interval-calibration twins; the pricing twins' SE ratio is published and
            # gated nowhere, as the declaration states (Fix-5 plan 6.0).
            pytest.skip("the truth rows declare the union-model SE screen")
        # A reported scenario passes by declaration, so the control reads its legs in gated
        # form: the question is whether the verdict could see a regression.  A record whose
        # every scenario is reported (``continuous-survival-bootstrap-cross-fitted``) would
        # otherwise accept any corruption.
        record = dataclasses.replace(_cheap(study), reported_scenarios=frozenset())
        baseline = independent_performance_tests(cell, record=record, n_jobs=1).set_index(
            "implementation"
        )
        for implementation in study.implementations:
            mutated = cell.copy()
            mutations[label](mutated, mutated["implementation"] == implementation)
            verdicts = independent_performance_tests(mutated, record=record, n_jobs=1).set_index(
                "implementation"
            )
            assert not bool(verdicts.loc[implementation, "passed"]), (
                f"a corrupted {label} for {implementation} was accepted"
            )
            for other in set(study.implementations) - {implementation}:
                assert bool(verdicts.loc[other, "passed"]) is bool(baseline.loc[other, "passed"]), (
                    f"corrupting {implementation}'s {label} implicated {other}"
                )

    @pytest.mark.verification
    def test_understated_standard_errors_fail_the_calibration_cell_alone(
        self, study: StudyRecord
    ) -> None:
        """The failure the primary study's one-sided coverage floor lets through.

        A reported standard error cut to an SE ratio of at most 0.90 (at least 10%) leaves true coverage at 0.922, which
        clears a 0.90 floor at 1,600 replications about two times in three, and sits inside the
        0.80--1.20 sanity band that :class:`~tests.studies.evidence.registry.Margins` refuses to
        let anyone tighten -- the band is a screen behind the coverage gate by construction.
        The calibration cell is the gate that catches it, so this mutation is what shows the
        cell is load bearing rather than decorative.
        """
        family = (
            "interval_calibration"
            if "interval_calibration" in study.property_cells
            else "clustered_inference"
        )
        if family not in study.property_cells:
            # The calibration-slope study tests a warning rule, not an interval.  Its only
            # standard-error claim is the primary SE-ratio verdict, and it declares no
            # calibration cell for this mutation to corrupt.
            pytest.skip(f"{study.slug} declares no interval-calibration cell")
        rows = _property_rows(study.slug)
        published = _property_summary(study.slug).set_index(["property", "cell"])
        calibration = published.loc[published.index.get_level_values(0) == family]
        # A positive published red because it reads conservative is left out, as the
        # learned-density arms of ``mtp-pricing`` are (SE ratio 1.05 to 1.11): a 10% cut moves
        # it into the band, which shows nothing about the gate.  A red positive that already
        # understates its error stays in, and the cut keeps it red.
        positive = calibration["role"] == "positive"
        conservative_red = ~calibration["passed"].astype(bool) & (calibration["se_ratio"] > 1.0)
        positive_cells = set(
            calibration.loc[positive & ~conservative_red].index.get_level_values(1)
        )
        if not positive_cells and not (calibration["role"] == "positive").any():
            # ``blip-projection-ladder``: a reporting record whose calibration cells are all
            # diagnostic. They publish no verdict, so a cut SE has none to move.
            pytest.skip(f"{study.slug} gates no calibration cell")
        mutated = rows.copy()
        mask = (mutated["property"] == family) & mutated["cell"].isin(positive_cells)
        assert mask.any(), "the study declares no calibration cell to corrupt"
        # Cut each cell to an SE ratio of at most 0.90: by 10%, or more where the committed
        # interval is over-wide (the X151-F5 leverage widening, SE ratios up to about 1.08),
        # where a flat 10% cut would leave a conservative interval inside the band.
        ratio = calibration["se_ratio"].droplevel(0)
        factor = mutated.loc[mask, "cell"].map(lambda cell: min(0.90, 0.90 / float(ratio[cell])))
        mutated.loc[mask, "std_error"] *= factor
        summary = study.properties().summarize_properties(mutated).set_index(["property", "cell"])
        changed = [(family, cell) for cell in positive_cells]
        assert not summary.loc[changed, "passed"].any()
        untouched = summary.index.drop(changed)
        # A cell that is red only through the worst case of the failure accounting reads True in
        # the module's summary, which has no accounting, and False in the published table.  The
        # summary must still read True there, so that the mutation moved nothing.
        worst_case = [key for key in untouched if key in _worst_case_only(study)]
        assert summary.loc[worst_case, "passed"].all()
        assert not published.loc[worst_case, "passed"].any()
        untouched = untouched.drop(worst_case)
        assert summary.loc[untouched, "passed"].equals(published.loc[untouched, "passed"]), (
            "corrupting the calibration cell moved a verdict somewhere else"
        )

    @pytest.mark.verification
    def test_a_collapsed_reported_error_fails_the_union_model_cells(
        self, study: StudyRecord
    ) -> None:
        """The failure a bias-only union-model verdict let through.

        A ``double_robustness`` cell fits at least one nuisance wrong on purpose, so nothing
        in the run guarantees the fit stayed well posed.  A univariate guard regression handed
        a constant single regressor reported a standard error 87.6 times its empirical spread,
        and the ``both_wrong`` control passed on its bias endpoint alone, because that endpoint
        is standardized by the *empirical* spread and never reads what the fit reported.

        :data:`~tests.studies.evidence.property_verdicts.UNION_MODEL_SE_BAND` is the screen,
        and it binds on no committed cell -- the family spans 0.61 to 3.01, which is the union
        model behaving as the theory allows.  A rule nothing can fail reads exactly like a rule
        nothing has broken, so this mutation is what makes it load bearing.

        Scaling ``std_error`` moves the reported error and nothing else: ``covered`` and
        ``rejected`` travel on the committed rows, and the bias endpoints are computed from the
        estimates.  So the mutation isolates the clause, and the untouched assertion below
        shows it reaches no other verdict.
        """
        families = property_verdicts.UNION_MODEL_FAMILIES.intersection(study.property_cells)
        if not families:
            pytest.skip("the study declares no union-model cells")
        rows = _property_rows(study.slug)
        published = _property_summary(study.slug).set_index(["property", "cell"])
        # A diagnostic row reports and is never red, so the screen does not reach it.
        union = published.loc[
            published.index.get_level_values(0).isin(families)
            & (published["role"] != property_verdicts.DIAGNOSTIC_ROLE)
        ]
        # At least one, not all of them: two registered rows publish a red union-model cell
        # under reporting policy, and a mutation whose cells were already failing would show
        # nothing.
        assert union["passed"].any(), "no union-model cell currently passes, so nothing can flip"

        mutated = rows.copy()
        mask = mutated["property"].isin(families)
        # Two orders of magnitude, which is the scale the collapse actually reached.  Every
        # committed cell starts above 0.61, so this clears the band's upper limit from every
        # one of them without depending on any study-specific value.
        mutated.loc[mask, "std_error"] *= 100.0
        summary = study.properties().summarize_properties(mutated).set_index(["property", "cell"])
        changed = list(union.index)
        assert not summary.loc[changed, "passed"].any(), (
            "a reported error 100 times the empirical spread still publishes a union-model pass"
        )
        assert summary.loc[changed, "bias_equivalent"].equals(
            published.loc[changed, "bias_equivalent"]
        ), "the mutation moved a bias endpoint, so it does not isolate the SE screen"
        untouched = summary.index.drop(changed)
        # The mutated summary is a complete-case one, so compare it with the committed rows'
        # complete-case verdicts: the committed failure accounting can turn an untouched cell
        # red on its worst case (canonical-stratified-incremental-msm's v0_ate_x2).
        complete = _complete_case_summary(study.slug).set_index(["property", "cell"])
        assert summary.loc[untouched, "passed"].equals(complete.loc[untouched, "passed"]), (
            "corrupting the union-model cells moved a verdict somewhere else"
        )

    @pytest.mark.verification
    def test_a_control_that_leaves_its_exact_limit_fails_alone(self, study: StudyRecord) -> None:
        """A control that reaches an exact limit answers to it, and a displaced one fails.

        A ``double_robustness`` ``both_wrong`` cell with a declared limit passes only when its
        bias interval clears the margin around the truth **and** lies inside the margin around
        the limit.  The second clause is invisible to every committed cell, because every
        committed control sits on its limit.  Moving one control's estimates four of its own
        spreads off the limit leaves the first clause satisfied and must flip the second, and
        the mutation must reach no other cell.
        """
        published = _property_summary(study.slug).set_index(["property", "cell"])
        if "alternative_bias_equivalent" not in published:
            pytest.skip(f"{study.slug} declares no control with an exact limit")
        declared = published.index[
            published["alternative_bias_equivalent"].notna()
            & (published["role"] == "control")
            & (published.index.get_level_values(0) == "double_robustness")
        ]
        if len(declared) == 0:
            pytest.skip(f"{study.slug} reads no exact limit for a double_robustness control")
        property_name, cell = declared[0]
        rows = _property_rows(study.slug)
        mutated = rows.copy()
        mask = (mutated["property"] == property_name) & (mutated["cell"] == cell)
        spread = float(mutated.loc[mask, "estimate"].std(ddof=1))
        mutated.loc[mask, "estimate"] += 4.0 * spread
        summary = study.properties().summarize_properties(mutated).set_index(["property", "cell"])
        assert not bool(summary.loc[(property_name, cell), "alternative_bias_equivalent"])
        assert not bool(summary.loc[(property_name, cell), "passed"])
        untouched = summary.index.drop([(property_name, cell)])
        assert summary.loc[untouched, "passed"].equals(published.loc[untouched, "passed"]), (
            "displacing one control from its limit moved a verdict somewhere else"
        )

    def test_a_material_subject_regression_fails_similarity_and_noninferiority(
        self, study: StudyRecord, cell: pd.DataFrame
    ) -> None:
        if study.reference is None:
            pytest.skip("study declares no comparison implementation")
        cheap = _cheap(study)
        mutated = cell.copy()
        mask = mutated["implementation"] == study.implementation
        shift = 4.0 * float(mutated.loc[mask, "estimate"].std(ddof=1))
        mutated.loc[mask, "estimate"] += shift
        mutated.loc[mask, "covered"] = 0
        summaries = summarize(mutated)
        performance = independent_performance_tests(mutated, record=cheap, n_jobs=1)
        verdict = equivalence(mutated, summaries, performance, record=cheap, n_jobs=1).iloc[0]
        assert not bool(verdict["paired_similarity"])
        assert not bool(verdict["subject_not_inferior"])
        assert not bool(verdict["passed"])

    def test_a_reference_regression_leaves_the_subject_standing(
        self, study: StudyRecord, cell: pd.DataFrame
    ) -> None:
        """The asymmetry the document promises, exhibited rather than described."""
        if study.reference is None:
            pytest.skip("study declares no comparison implementation")
        cheap = _cheap(study)
        mutated = cell.copy()
        mask = mutated["implementation"] == study.reference
        mutated.loc[mask, "covered"] = 0
        summaries = summarize(mutated)
        performance = independent_performance_tests(mutated, record=cheap, n_jobs=1)
        verdict = equivalence(mutated, summaries, performance, record=cheap, n_jobs=1).iloc[0]
        assert not bool(verdict["reference_valid"])
        assert bool(verdict["subject_valid"])
        assert bool(verdict["subject_not_inferior"]), (
            "a reference that covers nothing cannot make the subject inferior"
        )


#: The tolerance a committed truth is read back at.
#:
#: The truth a replication row carries and the truth :meth:`~cleverly.datasets.DGP.truth`
#: returns are the same quasi-Monte Carlo integral of the same law, so the only difference
#: either is entitled to is the decimal round trip through the committed CSV.
TRUTH_BINDING_TOLERANCE = 1e-12

#: How a study says which law each of its property cells samples from.
#:
#: A property module that defines this returns its declared
#: :class:`~tests.studies.evidence.properties.PropertyCell` objects, and the test below
#: recomputes every committed truth from the law each one names.
DECLARED_CELLS = "declared_cells"

#: Studies whose declared cells the truth-binding test reads.  Built by attribute rather
#: than listed, and ratcheted by
#: ``test_every_bounded_law_study_declares_the_cells_it_ran``: a study that moved onto the
#: bounded cross-fitted laws has to expose its cells, so a regeneration cannot publish a
#: truth belonging to the law it replaced.
#: Studies whose ``declared_cells`` serve the property differential and whose truths are not
#: a ``dgp.truth()`` integral, each with the test that binds its committed truths instead.
TRUTH_BOUND_ELSEWHERE: dict[str, str] = {
    "inverse-weight-calibration-families": (
        "a rate cell's truth is the nominal level 0.05, which no draw of a law integrates; "
        "tests/unit/test_inverse_weight_calibration_families_declared_design.py::"
        "test_every_committed_property_truth_is_declared binds every committed row"
    ),
    "inverse-weight-calibration-longitudinal": (
        "a rate cell's truth is the nominal level 0.05, which no draw of a law integrates; "
        "tests/unit/test_inverse_weight_calibration_longitudinal_design.py::"
        "test_every_committed_property_truth_is_declared binds every committed row"
    ),
    "msm-cumulative-bound": (
        "a declared cell names a law of its own and an arm, not a DGP; "
        "tests/unit/test_msm_cumulative_bound_design.py::"
        "test_every_committed_truth_is_its_law_s_own binds every committed row"
    ),
    "cumulative-bound-omission": (
        "a declared cell names a law of its own and an arm, not a DGP; "
        "tests/unit/test_cumulative_bound_omission_design.py::"
        "test_every_committed_truth_is_its_law_s_own binds every committed row"
    ),
    "cumulative-bound-rate": (
        "a declared cell names a group and an arm, not a DGP, and both of its laws share one "
        "exact (quadrature) truth; tests/unit/test_cumulative_bound_rate_design.py::"
        "test_every_committed_property_truth_is_its_law_s_own binds every committed row"
    ),
    "clustered-arm-reference": (
        "a declared cell names a law, an estimate and a reading, and its truth is the law's exact "
        "integral; tests/unit/test_clustered_arm_reference_design.py::"
        "test_every_committed_truth_is_the_laws_own binds every committed row"
    ),
    "working-model-few-events": (
        "a declared cell names a fit set, a target and a reading, and its truth is exact for the "
        "law; tests/unit/test_working_model_few_events_design.py::"
        "test_every_committed_truth_is_the_laws_own binds every committed row"
    ),
    "thin-node-supplement": (
        "a declared cell names a law, a visit and an arm, and its truth is exact for the law; "
        "tests/unit/test_thin_node_supplement_design.py::"
        "test_every_committed_truth_is_the_laws_own binds every committed row"
    ),
    "outcome-floor-targeting": (
        "a declared cell names a law, a target and a reading, and its truth is exact for the law; "
        "tests/unit/test_outcome_floor_targeting_design.py::"
        "test_every_committed_truth_is_the_laws_own binds every committed row"
    ),
    "replicate-thin-projections": (
        "a declared cell names a fit set, a target and a reading, and its truth is exact for the "
        "law; tests/unit/test_replicate_thin_projections_design.py::"
        "test_every_committed_truth_is_the_laws_own binds every committed row"
    ),
    "projection-thin-cells": (
        "a declared cell names a fit set, a target and a reading, and its truth is exact for the "
        "law; tests/unit/test_projection_thin_cells_design.py::"
        "test_every_committed_truth_is_the_laws_own binds every committed row"
    ),
    "snmm-clustered-thin": (
        "a declared cell names a fit set, an estimate and a reading, and its truth is a coefficient "
        "of the outcome formula; tests/unit/test_snmm_clustered_thin_design.py::"
        "test_every_committed_truth_is_the_laws_own binds every committed row"
    ),
    "snmm-few-rows": (
        "a declared cell names a fit set, an estimate and a reading, and its truth is exact for the "
        "law; tests/unit/test_snmm_few_rows_design.py::"
        "test_every_committed_truth_is_the_laws_own binds every committed row"
    ),
    "snmm-near-floor": (
        "a declared cell names a fit set and an estimate, and its truth is a coefficient of the "
        "outcome formula; tests/unit/test_snmm_near_floor_design.py::"
        "test_every_committed_truth_is_its_laws_own binds every committed row"
    ),
    "inverse-weight-calibration": (
        "a rate cell's truth is the nominal level 0.05 and B1's the SMD's null centre 0, which "
        "no draw of a law integrates; tests/unit/test_inverse_weight_calibration_design.py::"
        "test_every_committed_property_truth_is_declared binds every committed row"
    ),
    "variable-importance": (
        "its FWER rows carry the level and its FDR rows q m0 / m, which no law integrates; "
        "tests/unit/test_variable_importance_design.py::"
        "test_every_committed_property_truth_is_its_law_s_own binds every published row"
    ),
    "mediation-static": (
        "one robustness fit writes a row for each effect, so a cell names no single estimand; "
        "tests/unit/test_mediation_static_design.py::"
        "test_every_committed_property_truth_is_its_law_s_own binds every published row"
    ),
    "mediation-incremental": (
        "one robustness fit writes a row for each effect, so a cell names no single estimand; "
        "tests/unit/test_mediation_incremental_design.py::"
        "test_every_committed_property_truth_is_its_law_s_own binds every published row"
    ),
    "mediation-incremental-slow-g": (
        "one rung fit writes a row for each effect, so a cell names no single estimand; "
        "tests/unit/test_mediation_incremental_design.py::"
        "test_every_committed_property_truth_is_its_law_s_own binds every published row"
    ),
    "learner-assessment-reassignment": (
        "its rows map a committed run's per-sample readings, whose truths are a reading's "
        "band centre or a count, and no draw of a law; tests/unit/"
        "test_learner_assessment_reassignment_run.py::test_every_property_truth_is_declared binds "
        "every committed row"
    ),
    "learner-assessment-longitudinal": (
        "most of its rows read a learner check's flag, which no law integrates, and its direct "
        "rows read LC's, LM's or the IPSI truth; tests/unit/"
        "test_learner_assessment_longitudinal_design.py::"
        "test_every_committed_property_truth_is_its_law_s_own binds every committed row"
    ),
    "learner-assessment-dose": (
        "most of its rows read a learner check against its null (rho = 1, a zero moment or "
        "move), which no law integrates; tests/unit/test_learner_assessment_dose_design.py::"
        "test_every_committed_property_truth_is_its_law_s_own binds every committed row"
    ),
    "learner-assessment-families": (
        "most of its rows read a learner check against its null (a flag, an error of zero, a "
        "slope of one), which no law integrates; tests/unit/"
        "test_learner_assessment_families_design.py::"
        "test_every_committed_property_truth_is_its_law_s_own binds every committed row"
    ),
}
TRUTH_BOUND = tuple(
    study
    for study in STUDIES
    if hasattr(study.properties(), DECLARED_CELLS) and study.slug not in TRUTH_BOUND_ELSEWHERE
)
TRUTH_BOUND_IDS = [study.slug for study in TRUTH_BOUND]

#: The module whose presence in a study's manifest means its property cells are bounded.
BOUNDED_LAW_MODULE = "tests/studies/bounded_cv_laws.py"


def _truth_findings(study: StudyRecord, rows: pd.DataFrame) -> list[str]:
    """Every committed property truth that is not its declared law's own.

    Returned rather than asserted, so the deliberate-mutation control below can perturb one
    truth and require the same function to find it.
    """
    declared = {
        (cell.property, cell.cell): cell for cell in getattr(study.properties(), DECLARED_CELLS)()
    }
    positions = rows.groupby(["property", "cell"]).indices
    published = set(positions)
    if published != set(declared):
        return [f"{sorted(published ^ set(declared))} appear in one of the row file and the cells"]
    findings: list[str] = []
    varying = frozenset(getattr(study.properties(), "REPLICATE_TRUTH_CELLS", ()))
    for key, cell in declared.items():
        selected = rows.iloc[positions[key]]
        if key[1] in varying:
            # The truth is a per-replication quantity: recompute it for the first, middle
            # and last replication from the study's own hook, and compare row by row.
            ids = sorted(selected["replicate"].unique())
            for replicate in (ids[0], ids[len(ids) // 2], ids[-1]):
                recomputed = float(study.properties().replicate_truth(key[1], int(replicate)))
                published = selected.loc[selected["replicate"] == replicate, "truth"].to_numpy(
                    dtype=float
                )
                if not np.allclose(
                    published,
                    recomputed,
                    rtol=TRUTH_BINDING_TOLERANCE,
                    atol=TRUTH_ABSOLUTE_FLOOR,
                ):
                    findings.append(
                        f"{key[0]}/{key[1]} replicate {replicate} publishes truth "
                        f"{published[0]!r}, and its sample's own truth is {recomputed!r}"
                    )
            continue
        expected = float(cell.dgp.truth()[cell.estimand])
        observed = selected["truth"].to_numpy(dtype=float)
        if not np.allclose(
            observed, expected, rtol=TRUTH_BINDING_TOLERANCE, atol=TRUTH_ABSOLUTE_FLOOR
        ):
            findings.append(
                f"{key[0]}/{key[1]} publishes truth {observed[0]!r} for {cell.estimand!r}, "
                f"and {cell.dgp.name} integrates to {expected!r}"
            )
    return findings


class TestPropertyTruthsAreTheDeclaredLawsOwn:
    """A committed truth is the law's integral, not a number left over from another law."""

    def test_every_bounded_law_study_declares_the_cells_it_ran(self, study: StudyRecord) -> None:
        """The ratchet, so the check below cannot go quiet by covering nothing.

        A cross-fitted row that swaps its Gaussian law for a bounded twin changes every
        truth it publishes. Nothing else here would notice: the coverage flag is rebuilt
        from the same joined truth, and a summary recomputed from the rows agrees with
        itself whatever the truth column holds.
        """
        if BOUNDED_LAW_MODULE not in study.modules:
            return
        assert hasattr(study.properties(), DECLARED_CELLS), (
            f"{study.slug} records {BOUNDED_LAW_MODULE}, so its property cells name bounded "
            f"laws. Give {study.properties_module} a {DECLARED_CELLS}() function returning "
            f"them, so its committed truths are read back against the laws that produced them"
        )

    @pytest.mark.parametrize("study", TRUTH_BOUND, ids=TRUTH_BOUND_IDS)
    def test_each_committed_truth_is_the_declared_laws_integral(self, study: StudyRecord) -> None:
        assert TRUTH_BOUND, "no study exposes its declared cells, so this test checks nothing"
        findings = _truth_findings(
            study, _property_columns(study, ("property", "cell", "replicate", "truth"))
        )
        assert findings == [], "\n".join(findings)

    @staticmethod
    def _rows_from(study: StudyRecord) -> pd.DataFrame:
        """One row per declared cell, carrying that cell's own law's truth.

        Built here rather than read from the committed file, so the control states what the
        checker does and not what a particular study last published.
        """
        cells = getattr(study.properties(), DECLARED_CELLS)()
        return pd.DataFrame(
            {
                "property": [cell.property for cell in cells],
                "cell": [cell.cell for cell in cells],
                "truth": [float(cell.dgp.truth()[cell.estimand]) for cell in cells],
            }
        )

    def test_a_truth_displaced_below_the_tolerance_is_reported(self) -> None:
        """Deliberate mutation: shift one family's truth, and require the shift to be found.

        ``1e-9`` relative is three orders above the tolerance and far below anything a
        reader would see in a printed table, so the control shows the check resolves a
        wrong law rather than only a grossly wrong number.
        """
        study = TRUTH_BOUND[0]
        clean = self._rows_from(study)
        assert _truth_findings(study, clean) == []
        mutated = clean.copy()
        target = mutated["property"] == "double_robustness"
        assert target.any()
        shift = (mutated.loc[target, "truth"] * 1e-9).abs()
        # The control must clear the absolute floor too, or a small truth would hide it.
        assert float(shift.min()) > 10 * TRUTH_ABSOLUTE_FLOOR
        mutated.loc[target, "truth"] *= 1.0 + 1e-9
        findings = _truth_findings(study, mutated)
        assert len(findings) == int(target.sum())
        assert all("double_robustness" in finding for finding in findings)

    def test_a_cell_missing_from_the_rows_is_reported(self) -> None:
        """The other half: a declared cell the row file never published."""
        study = TRUTH_BOUND[0]
        clean = self._rows_from(study)
        findings = _truth_findings(study, clean.iloc[1:])
        assert len(findings) == 1
        assert str(clean["cell"].iloc[0]) in findings[0]


#: Comparisons where neither side publishes a plug-in, but whose failing per-draw agreement
#: verdict itself separates targeting from a plug-in: slug -> (the unit test that shows it, why).
#: :func:`test_an_agreement_targeting_witness_stays_honest` requires the reference's plug-in to
#: stay absent, no ``targeting_necessity`` family, and the named test to exist.
AGREEMENT_TARGETING_WITNESSES: dict[str, tuple[str, str]] = {
    "two-phase-tmle": (
        "tests/unit/test_two_phase_txshift_reference.py::"
        "test_a_subject_left_at_its_plug_in_would_fail_the_agreement",
        "the committed txshift estimates (its first pass) move off its plug-in by more than the "
        "0.5-SE per-draw agreement bound on pinned draws, so a subject that skipped "
        "targeting would fail the strict agreement verdict on the committed rows",
    ),
}


#: Comparisons whose reference publishes no plug-in and that declare no ``targeting_necessity``
#: family, each with the registered sibling study that measures the same subject's targeting and
#: the reason the gate below is waived.  The waiver is narrow on purpose:
#: :func:`test_a_plug_in_waiver_stays_honest` requires the reference's ``initial_estimate`` to be
#: absent in every row, the subject's to be committed in every row and moved, and the sibling to
#: run the same implementation and publish its targeting-gain clause.  A study whose reference
#: publishes a plug-in can never be covered by an entry here.
PLUG_IN_WAIVERS: dict[str, tuple[str, str]] = {
    "dose-response-npcausal": (
        "dose-response",
        "npcausal ctseff is a one-step estimator that publishes no plug-in, so its runner writes "
        "initial_estimate as NA; the subject's untargeted plug-in is committed beside every "
        "targeted estimate, and the sibling dose-response study's double_robustness family "
        "gates the targeting gain (targeting_gain and targeting_gain_past_truth) of the same "
        "DoseResponseTMLE fit, so a targeting_necessity family here would repeat that clause",
    ),
}

#: Studies whose reference publishes a plug-in that its fluctuation cannot move, by
#: construction: slug -> (the registered study that pairs the same reference's targeting step,
#: why).  The paired estimate equals its plug-in to rounding, so the floor below would fail a
#: comparison that is exact by design; the waiver stays only while that holds
#: (``test_an_inert_reference_waiver_stays_honest``).
INERT_REFERENCE_WAIVERS: dict[str, tuple[str, str]] = {
    "eliminated-competing-events": (
        "canonical-ltmle-competing",
        "the lmtp comparator (X91) reads saturated cell-mean regressions and saturated supplied "
        "ratios, so both fluctuations solve their score at zero and the G1 gate reads the "
        "eliminated recursion and its influence curve, not targeting; canonical-ltmle-competing "
        "pairs lmtp's targeting step on the same law, and this study's double_robustness "
        "family gates the subject's",
    ),
}
#: The largest estimate-minus-plug-in move an inert reference may show.
INERT_REFERENCE_MOVE = 1e-6


#: Studies whose ``declared_cells`` serve the property differential only and name no sampled
#: law: each key draws from its own labelled stream (``stream_seed`` over the family, the
#: pipeline and the index), so ``(law, seed)`` does not identify a stream. Each names the test
#: that checks every key's seed is distinct instead.
STREAM_SEEDED_STUDIES: dict[str, str] = {
    # The named test also holds the cell codes distinct; ``SeedSequence`` spawn keys do the rest.
    "clustered-arm-reference": (
        "tests/unit/test_clustered_arm_reference_design.py::test_a_smoke_and_the_pilot_never_draw_a_declared_sample"
    ),
    "working-model-few-events": (
        "tests/unit/test_working_model_few_events_design.py::"
        "test_a_smoke_and_the_pilot_never_draw_a_declared_sample"
    ),
    "thin-node-supplement": (
        "tests/unit/test_thin_node_supplement_design.py::"
        "test_the_run_the_smoke_and_the_pilot_draw_apart"
    ),
    "outcome-floor-targeting": (
        "tests/unit/test_outcome_floor_targeting_design.py::"
        "test_a_smoke_and_the_pilot_never_draw_a_declared_sample"
    ),
    "replicate-thin-projections": (
        "tests/unit/test_replicate_thin_projections_design.py::"
        "test_a_smoke_and_the_pilot_never_draw_a_declared_sample"
    ),
    "projection-thin-cells": (
        "tests/unit/test_projection_thin_cells_design.py::"
        "test_a_smoke_and_the_pilot_never_draw_a_declared_sample"
    ),
    "snmm-clustered-thin": (
        "tests/unit/test_snmm_clustered_thin_design.py::"
        "test_a_smoke_and_the_pilot_never_draw_a_declared_sample"
    ),
    "snmm-few-rows": (
        "tests/unit/test_snmm_few_rows_design.py::"
        "test_a_smoke_and_the_pilot_never_draw_a_declared_sample"
    ),
    "snmm-near-floor": (
        "tests/unit/test_snmm_near_floor_design.py::test_a_smoke_never_draws_a_declared_sample"
    ),
    "msm-cumulative-bound": (
        "tests/unit/test_msm_cumulative_bound_design.py::test_the_run_and_a_smoke_draw_apart"
    ),
    "cumulative-bound-omission": (
        "tests/unit/test_cumulative_bound_omission_design.py::"
        "test_the_run_the_smoke_and_the_pilot_draw_apart"
    ),
    "cumulative-bound-rate": (
        "tests/unit/test_cumulative_bound_rate_design.py::"
        "test_the_draws_are_shared_within_a_cell_and_disjoint_across_streams"
    ),
    "inverse-weight-calibration-families": (
        "tests/unit/test_inverse_weight_calibration_families_declared_design.py::"
        "test_every_sample_seed_of_the_run_and_the_pilot_is_distinct"
    ),
    "inverse-weight-calibration-longitudinal": (
        "tests/unit/test_inverse_weight_calibration_longitudinal_design.py::"
        "test_every_sample_seed_of_the_run_and_the_pilot_is_distinct"
    ),
    "inverse-weight-calibration": (
        "tests/unit/test_inverse_weight_calibration_design.py::"
        "test_every_sample_seed_of_the_run_and_the_pilot_is_distinct"
    ),
    "learner-assessment-reassignment": (
        "tests/unit/test_learner_assessment_reassignment_run.py::"
        "test_the_run_seeds_are_distinct_across_blocks_and_entries"
    ),
    "learner-assessment-dose": (
        "tests/unit/test_learner_assessment_dose_design.py::"
        "test_seeds_are_distinct_across_families_and_sets"
    ),
    "learner-assessment-families": (
        "tests/unit/test_learner_assessment_families_design.py::"
        "test_seeds_are_off_the_probes_and_distinct_across_stages"
    ),
    "learner-assessment-longitudinal": (
        "tests/unit/test_learner_assessment_longitudinal_design.py::"
        "test_seeds_are_off_the_probes_and_distinct"
    ),
}


class TestTheStudyStillMeasuresTheCode:
    """The study declarations remain reproducible inputs to selective regeneration."""

    def test_each_study_draws_from_the_seed_it_publishes(self, study: StudyRecord) -> None:
        """The manifest's ``seed`` has to be the seed the samples actually came from.

        It was not.  Two studies imported the ordinary-TMLE runner's ready-made
        ``draw_scenario``, which closes over *its* record, so three rows sampled from one seed
        while each published a different one -- and neither of the two could be reproduced
        from what it published.  Nothing failed, because every other check in this module
        reads the committed rows and the runner through the same wrong door.
        """
        runner = study.runner()
        for scenario in study.scenarios:
            # One study declares a size for each law, and its runner refuses any other.
            n = runner.CELLS[scenario].n if study.slug == "clustered-arm-reference" else study.n
            drawn, _ = runner.draw_scenario(scenario, n, 0)
            # Rebuilt from the published seed through the law's own sampler rather than
            # through the runner again, which is what makes this a check on the seed and not
            # a restatement of whatever the runner did.
            seed = replicate_seed(study, scenario, 0)
            # Through the runner, never through a law this test picked: a fallback here
            # would audit a study against *this module's* scenarios rather than its own,
            # and a study whose laws differ would pass by being redirected.
            expected, _ = runner.draw_from_seed(scenario, n, seed)
            pd.testing.assert_frame_equal(drawn, expected)

    def test_the_registered_studies_do_not_share_their_samples(self) -> None:
        """Three rows drawn from one seed are one experiment reported three times."""
        for scenario in STUDIES[0].scenarios:
            frames = [
                other.runner().draw_scenario(scenario, 200, 0)[0]
                for other in STUDIES
                if scenario in other.scenarios
            ]
            for index, frame in enumerate(frames):
                for other in frames[index + 1 :]:
                    assert not frame.equals(other), (
                        f"two registered studies draw the identical {scenario} sample, so their "
                        f"results are one draw's luck reported twice"
                    )

    def test_a_stream_seeded_study_names_a_seed_test_that_exists(self) -> None:
        import importlib

        for slug, where in STREAM_SEEDED_STUDIES.items():
            path, name = where.split("::")
            module = importlib.import_module(path.removesuffix(".py").replace("/", "."))
            assert callable(getattr(module, name, None)), f"{slug} names {where}, which is gone"

    def test_property_families_do_not_reuse_a_law_and_seed(self, study: StudyRecord) -> None:
        """Different claims need independent sample streams within one property study.

        A family in ``DIAGNOSTIC_PROPERTIES`` publishes a reading and no verdict, so it may read
        the fits of another family and does not count as a claim on the stream.  Every other
        family still needs a stream of its own, except the one pair of a study that
        ``SAME_DRAW_FAMILIES`` names.
        """
        declared_cells = getattr(study.properties(), "declared_cells", None)
        if declared_cells is None or study.slug in STREAM_SEEDED_STUDIES:
            return
        by_stream: dict[tuple[str, int], set[str]] = {}
        diagnostic = _diagnostic_families(study.slug)
        for cell in declared_cells():
            if cell.property in diagnostic:
                continue
            by_stream.setdefault((cell.dgp.name, cell.seed), set()).add(cell.property)
        collisions = {
            stream: sorted(properties)
            for stream, properties in by_stream.items()
            if len(properties) > 1
            and frozenset(properties) not in SAME_DRAW_FAMILIES.get(study.slug, ())
        }
        assert not collisions, f"property families reuse sample streams: {collisions}"

    def test_the_reference_moved_its_estimates_off_the_plug_in(
        self, study: StudyRecord, rows: pd.DataFrame
    ) -> None:
        """A floor: somewhere in the file, the reference's fluctuation was not a no-op.

        ``tmle3`` reports the pre-targeting plug-in beside the targeted estimate, so at least
        one target has to have moved: an exact-agreement check goes blind precisely where the
        fluctuation is zero.

        **What this is not** is a per-replication guarantee, and it cannot be made into one.
        Targeting is legitimately inert for whole cells of a registered study: a C-TMLE
        selector that chooses the empty path does not fluctuate at all, and the median
        ``|estimate - initial| / std_error`` is exactly ``0`` for ``canonical-ctmle-selector``
        and for ``canonical-tmle``'s least-moved estimand.  Requiring a fixed replication to
        move, at any absolute or relative threshold, fails those studies for behaving
        correctly.  It is also blind to *how far*: the longitudinal report's whole file clears
        this by a factor of two.

        So the strength of each study's witness is published rather than gated here --
        ``max_targeting_displacement`` and ``median_targeting_displacement`` put it in the
        measured table, and a study whose comparison cannot separate an untargeted plug-in
        carries a ``targeting_necessity`` family that can.

        **A one-step comparator has no plug-in to move off.**  ``npcausal``'s ``ipsi`` adds the
        correction to an average of influence values and never forms an untargeted estimate, so
        there is no second number for its runner to publish.  Writing the estimate twice would
        answer this check with a tautology, so the runner writes nothing and this check requires
        the study to carry the family that can separate the two instead.  The distinction is the
        point: an absent column says the quantity does not exist, and a repeated one would say it
        exists and did not move.

        A comparison whose subject's targeting another registered study already gates may name
        that study in :data:`PLUG_IN_WAIVERS` instead of repeating the family.
        """
        if study.reference is None:
            pytest.skip("study declares no comparison implementation")
        reference = rows.loc[rows["implementation"] == study.reference]
        if reference["initial_estimate"].isna().all():
            if study.slug in AGREEMENT_TARGETING_WITNESSES:
                witness, reason = AGREEMENT_TARGETING_WITNESSES[study.slug]
                pytest.skip(f"{study.reference} publishes no plug-in; {witness}: {reason}")
            if study.slug in PLUG_IN_WAIVERS:
                sibling, reason = PLUG_IN_WAIVERS[study.slug]
                pytest.skip(
                    f"{study.reference} publishes no plug-in; {sibling} measures it: {reason}"
                )
            assert "targeting_necessity" in study.property_cells, (
                f"{study.slug} publishes no plug-in for {study.reference} and declares no "
                f"targeting_necessity family, so nothing separates targeting from a plug-in"
            )
            pytest.skip(f"{study.reference} publishes no untargeted plug-in")
        # A comparator can lack a plug-in for one model only: survtmle 1.1.1's bounded mean
        # method crashes under Gcomp = TRUE, so survival-node-bounds publishes the plug-in of
        # its hazard model alone.  Within each model the plug-in is all or nothing.
        present = reference["initial_estimate"].notna().groupby(reference["scenario"])
        mixed = sorted(name for name, flags in present if flags.any() and not flags.all())
        assert not mixed, (
            f"the reference publishes a plug-in for some replications and not others in {mixed}"
        )
        published = reference.loc[reference["initial_estimate"].notna()]
        moved = (published["estimate"] - published["initial_estimate"]).abs()
        if study.slug in INERT_REFERENCE_WAIVERS:
            sibling, reason = INERT_REFERENCE_WAIVERS[study.slug]
            pytest.skip(f"{study.reference}'s fluctuation is zero by design; {sibling}: {reason}")
        assert moved.max() > 1e-3, moved.describe()

    @pytest.mark.parametrize("slug", sorted(INERT_REFERENCE_WAIVERS))
    def test_an_inert_reference_waiver_stays_honest(self, slug: str) -> None:
        """Each :data:`INERT_REFERENCE_WAIVERS` entry still describes an inert reference."""
        study = STUDY_BY_SLUG[slug]
        sibling_slug, reason = INERT_REFERENCE_WAIVERS[slug]
        assert reason and study.reference is not None
        sibling = STUDY_BY_SLUG[sibling_slug]
        assert sibling.reference == study.reference, (sibling_slug, sibling.reference)
        assert sibling_slug not in INERT_REFERENCE_WAIVERS | PLUG_IN_WAIVERS, sibling_slug
        sibling_rows = _replication_rows(sibling_slug)
        targeted = sibling_rows.loc[sibling_rows["implementation"] == sibling.reference]
        targeted = targeted.loc[targeted["initial_estimate"].notna()]
        assert (targeted["estimate"] - targeted["initial_estimate"]).abs().max() > 1e-3, (
            f"{sibling_slug}'s {sibling.reference} rows do not move off their plug-in"
        )
        rows = _replication_rows(slug)
        reference = rows.loc[rows["implementation"] == study.reference]
        assert len(reference) and reference["initial_estimate"].notna().all()
        moved = (reference["estimate"] - reference["initial_estimate"]).abs()
        assert moved.max() <= INERT_REFERENCE_MOVE, (
            f"{study.reference} moves off its plug-in in {slug}, so the floor must read it"
        )

    @pytest.mark.parametrize("slug", sorted(PLUG_IN_WAIVERS))
    def test_a_plug_in_waiver_stays_honest(self, slug: str) -> None:
        """Each :data:`PLUG_IN_WAIVERS` entry still describes a study that needs it."""
        study = STUDY_BY_SLUG[slug]
        sibling_slug, reason = PLUG_IN_WAIVERS[slug]
        assert reason
        assert study.reference is not None, f"{slug} has no reference, so it needs no waiver"
        assert "targeting_necessity" not in study.property_cells, (
            f"{slug} declares targeting_necessity, so the gate holds and the waiver is stale"
        )
        rows = _replication_rows(slug)
        reference = rows.loc[rows["implementation"] == study.reference, "initial_estimate"]
        assert len(reference) and reference.isna().all(), (
            f"{study.reference} publishes a plug-in in {slug}, so the gate must read it"
        )
        subject = rows.loc[rows["implementation"] == study.implementation]
        assert len(subject) and subject["initial_estimate"].notna().all(), (
            f"{slug} must commit the subject's plug-in beside every targeted estimate"
        )
        assert (subject["estimate"] - subject["initial_estimate"]).abs().max() > 1e-3
        sibling = STUDY_BY_SLUG[sibling_slug]
        assert sibling.implementation == study.implementation, (
            f"{sibling_slug} measures another implementation's targeting"
        )
        published = pd.read_csv(sibling.artifact("properties.csv"))
        clause = published.loc[
            published["property"] == "double_robustness",
            ["targeting_gain", "targeting_gain_past_truth"],
        ]
        assert len(clause) and clause.notna().all().all(), (
            f"{sibling_slug} publishes no targeting-gain clause, so nothing measures targeting"
        )

    @pytest.mark.parametrize("slug", sorted(AGREEMENT_TARGETING_WITNESSES))
    def test_an_agreement_targeting_witness_stays_honest(self, slug: str) -> None:
        """Each :data:`AGREEMENT_TARGETING_WITNESSES` entry still names a live witness."""
        study = STUDY_BY_SLUG[slug]
        witness, reason = AGREEMENT_TARGETING_WITNESSES[slug]
        assert reason and study.reference is not None
        assert "targeting_necessity" not in study.property_cells
        rows = _replication_rows(slug)
        reference = rows.loc[rows["implementation"] == study.reference, "initial_estimate"]
        assert len(reference) and reference.isna().all(), (
            f"{study.reference} publishes a plug-in in {slug}, so the gate must read it"
        )
        path, name = witness.split("::")
        assert f"def {name}(" in (ROOT / path).read_text(encoding="utf-8"), witness

    def test_native_interval_scales_are_recorded_instead_of_forced_to_match(
        self, study: StudyRecord, rows: pd.DataFrame
    ) -> None:
        for estimand in study.incomparable_se:
            scales = (
                rows.loc[rows["estimand"] == estimand]
                .groupby("implementation")["inference_scale"]
                .nunique()
            )
            assert (scales == 1).all()
            reported = set(
                rows.loc[rows["estimand"] == estimand, "inference_scale"].drop_duplicates()
            )
            assert len(reported) > 1, (
                f"{estimand} is declared incomparable but both implementations report the "
                f"same scale {reported}, so the exemption is not earned"
            )

    def test_the_ratio_estimands_report_on_the_log_scale(
        self, study: StudyRecord, rows: pd.DataFrame
    ) -> None:
        for estimand in ("rr", "or"):
            if estimand not in study.estimands:
                continue
            assert set(rows.loc[rows["estimand"] == estimand, "inference_scale"]) == {"log"}
            selected = rows.loc[rows["estimand"] == estimand]
            assert np.allclose(
                selected["inference_estimate"], np.log(selected["estimate"]), rtol=1e-9
            )


GRID = ROOT / "docs" / "technical-reference" / "method-evidence" / "validation-grid.md"

#: The grid's header, in order.  The first study's row split a single "paper-property study"
#: column in two: 34 of the tests it was credited with are per-implementation performance
#: tests, half of them measuring the R reference, and none of them is a property from the TMLE
#: paper.  Every column name says whose implementation its cell is about, because the grid's
#: subject is ``cleverly`` and a reader has to be able to see that without opening a study.
#: The ``family`` column is the exception: it repeats the index caption that holds the study's
#: page, which ``TestTheStudyPagesArePlacedByFamily`` in ``test_method_evidence_pages.py`` checks.
GRID_COLUMNS = (
    "family",
    "method in `cleverly`",
    "canonical implementation compared",
    "estimands validated",
    "accuracy vs known truth",
    "`cleverly` vs canonical",
    "theory properties",
    "study design and headline results",
    "limitations",
)

#: Which cell carries which pair of counts, and which quantities they must equal.
COUNTED = {
    "accuracy vs known truth": ("independent_tests_passed", "independent_tests_total"),
    "`cleverly` vs canonical": ("paired_tests_passed", "paired_tests_total"),
    "theory properties": ("property_cells_passed", "property_cells_total"),
}

#: Quantities the headline cell must publish, and the label each is written behind.  Checked
#: by containment of the rendered value, so an edited number fails rather than drifting.
HEADLINE = {
    "worst standardized bias": "max_standardized_bias",
    "lowest coverage": "min_coverage",
}


MEASURED_COLUMNS = ("quantity", "value", "source")

LINK = re.compile(r"\]\(([^)\s]+)\)")
COUNT = re.compile(r"(\d+)/(\d+)")


#: Efficiency language, but not the "efficien" inside "coefficient", which an MSM row names.
_EFFICIENCY = re.compile(r"(?<!co)efficien", re.IGNORECASE)


def _mentions_efficiency(text: str) -> bool:
    return _EFFICIENCY.search(text) is not None


def test_a_coefficient_is_not_efficiency_language() -> None:
    assert not _mentions_efficiency("treatment coefficient of the logit MSM")
    assert _mentions_efficiency("exact-EIF efficiency and calibration")
    assert _mentions_efficiency("an independently computed Efficiency bound")


def _grid() -> dict[str, dict[str, str]]:
    rows = {row["method in `cleverly`"]: row for row in pipe_table(GRID, GRID_COLUMNS)}
    assert len(rows) == len(pipe_table(GRID, GRID_COLUMNS)), "the grid has a duplicate method"
    return rows


class TestTheMethodEvidenceGrid:
    """The implementation validation grid against the register and committed results.

    The grid arrived as a note: nothing read it, its counts were typed, and one of them counted
    the wrong study.  These tests are what make it a gate instead, and they are written against
    the register rather than against any one row, so the next method to be added inherits them.

    The grid lists validation rows only.  A study with no property cell and no reference is not
    one (``method-benchmarking.md``, "Adding a method row"), so these tests read the studies
    that declare property cells or a reference.  A comparator-backed study with no property
    cell has a row that rests on the comparison and the truth tests.
    """

    @pytest.fixture(params=VALIDATION_STUDIES, ids=[study.slug for study in VALIDATION_STUDIES])
    def study(self, request: pytest.FixtureRequest) -> StudyRecord:
        return request.param

    def test_every_registered_study_has_a_row_and_every_row_a_study(self) -> None:
        rows = set(_grid())
        studies = {study.name for study in VALIDATION_STUDIES}
        assert rows == studies, (
            f"rows with no registered validation study {sorted(rows - studies)}, validation "
            f"studies with no row {sorted(studies - rows)}. A study whose results are committed "
            f"but unrowed is one no reader is routed to"
        )

    def test_the_row_points_at_the_registered_studys_document(self, study: StudyRecord) -> None:
        """Every link in a row reaches that study's own page, and the row links somewhere.

        This replaced an anchor check.  Each study used to be one ``##`` section of a shared
        document, so "the row cites its own section" needed the fragment to be read.  A study
        is now its own page, which makes the path alone the stronger statement: a row that
        reached the wrong study would fail here whether or not it carried a fragment.
        """
        row = _grid()[study.name]
        targets = [target for cell in row.values() for target in LINK.findall(cell)]
        assert targets, (
            "the row links to nothing, so it stands in for the run rather than citing it"
        )
        for target in targets:
            path, _, _ = target.partition("#")
            resolved = (GRID.parent / path).resolve()
            assert resolved == study.document_path.resolve(), (
                f"{study.slug}'s row links to {path}, not to its registered document "
                f"{study.document}"
            )

    @pytest.mark.parametrize("column", sorted(COUNTED))
    def test_every_count_is_derived_from_the_committed_results(
        self, study: StudyRecord, column: str
    ) -> None:
        """The 34/34 that counted a different study is why this is not read by eye."""
        cell = _grid()[study.name][column]
        if column == "theory properties" and not study.property_cells:
            assert NO_PROPERTY_CELLS in cell, (
                f"{study.slug} declares no property cell, so its theory-properties cell reads "
                f"{NO_PROPERTY_CELLS!r}"
            )
            return
        found = COUNT.findall(cell)
        passed_name, total_name = COUNTED[column]
        if column == "`cleverly` vs canonical" and study.paired_role == "descriptive":
            # A descriptive comparison counts no passes, so its cell carries no count.
            assert found == [], f"{column!r} is descriptive and carries no count, found {found}"
            assert "descriptive" in cell, f"{column!r} must say the comparison is descriptive"
            return
        assert len(found) == 1, f"{column!r} should carry exactly one count, found {found}"
        data = _artifacts(study.slug)
        passed, total = (int(part) for part in found[0])
        assert total == int(value(study, total_name, data)), (
            f"{column!r} claims {total} tests; {total_name} is "
            f"{int(value(study, total_name, data))}"
        )
        assert passed == int(value(study, passed_name, data)), (
            f"{column!r} claims {passed} passed; {passed_name} is "
            f"{int(value(study, passed_name, data))}"
        )

    def test_confidence_level_is_described_as_a_bound_not_a_pass_rate(
        self, study: StudyRecord
    ) -> None:
        for column in ("accuracy vs known truth", "`cleverly` vs canonical"):
            cell = _grid()[study.name][column]
            if "0/0" in cell:
                continue
            assert "using 99% confidence bounds" in cell
            assert "pass at 99%" not in cell

    def test_efficiency_claim_requires_an_independent_bound(self, study: StudyRecord) -> None:
        if not study.property_cells:
            assert not _mentions_efficiency(_grid()[study.name]["theory properties"])
            return
        properties = _artifacts(study.slug)["properties"]
        columns = [name for name in properties if name.startswith("efficiency_")]
        has_bound = bool(columns) and bool(properties[columns].notna().any().any())
        claim = _mentions_efficiency(_grid()[study.name]["theory properties"])
        assert claim == has_bound, (
            f"{study.slug}'s grid efficiency claim is {claim}, but its committed properties "
            f"carry an independent efficiency comparison={has_bound}"
        )

    def test_the_canonical_implementation_cell_names_the_registered_reference(
        self, study: StudyRecord
    ) -> None:
        """The cell has to identify the comparator by its pin, not by its name.

        A package name alone dates: ``tmle3`` has meant several different implementations.  What
        makes the row reproducible is the commit the container actually built, so every pin the
        manifest recorded must appear in the cell -- and a study with no comparator has to say so
        rather than leaving the column to be read as an oversight.
        """
        cell = _grid()[study.name]["canonical implementation compared"]
        reference = json.loads(study.artifact("manifest.json").read_text(encoding="utf-8"))[
            "generated_with"
        ].get("reference")
        if study.comparator_state == "pending":
            assert reference is None, "a pending comparator has no reference provenance"
            assert PENDING_LABEL in cell, f"{study.slug}'s cell must carry {PENDING_LABEL!r}"
            assert str(study.pending_reference) in cell, (
                f"{study.slug}'s cell must name the pending comparator {study.pending_reference}"
            )
            assert "none claimed" not in cell.casefold(), (
                f"{study.slug} declares a pending comparator; its cell must not read as none"
            )
            return
        if study.reference is None:
            assert reference is None, "the record claims no comparator but the manifest names one"
            assert "none claimed" in cell.casefold(), (
                f"{study.slug} has no comparator; its cell must say so rather than being vague"
            )
            return
        assert reference is not None, "the record names a comparator the manifest does not"
        pins = {
            key: str(recorded)
            for key, recorded in reference.items()
            if key.endswith("_commit") or key.endswith("_version")
        }
        assert pins, f"{study.slug}'s manifest records no comparator pin to check the cell against"
        missing = [
            f"{key}={recorded}"
            for key, recorded in pins.items()
            if (recorded[:7] if key.endswith("_commit") else recorded) not in cell
        ]
        assert missing == [], (
            f"{study.slug}'s cell does not name {missing}. A reader cannot rebuild the comparison "
            f"from a package name alone"
        )

    def test_the_headline_results_are_the_committed_ones(self, study: StudyRecord) -> None:
        """The one grid column carrying measured numbers rather than verdicts."""
        cell = _grid()[study.name]["study design and headline results"]
        data = _artifacts(study.slug)
        missing = [
            f"{label} {render(value(study, quantity, data))}"
            for label, quantity in HEADLINE.items()
            if f"{label} {render(value(study, quantity, data))}" not in cell
        ]
        for shown in (f"{study.replicates:,}", f"{study.n:,}"):
            if shown not in cell:
                missing.append(shown)
        assert missing == [], (
            f"{study.slug}'s headline cell does not publish {missing}. Every number here is "
            f"derived, so an edited one is a failure rather than a stale reading"
        )

    def test_no_cell_is_left_to_the_reader(self, study: StudyRecord) -> None:
        # The family cell is a caption such as "DR-TMLE", short by design, and
        # TestTheStudyPagesArePlacedByFamily checks it against the index.
        blank = [
            column
            for column, cell in _grid()[study.name].items()
            if column != "family" and (len(cell) < 20 or cell in {"-", "--", "—", ""})
        ]
        assert blank == [], (
            f"{study.slug}'s row says nothing in {blank}. The limitations column in particular: "
            f"every study goes blind somewhere, so an empty one has not been thought about"
        )


class TestTheQuotedMeasurements:
    """Every number the study document prints, against the artefacts it printed them from."""

    def test_every_quoted_value_is_the_one_the_generator_writes(self, study: StudyRecord) -> None:
        """Not merely *a* rounding of the computed value, but the one ``fill`` would write.

        ``claims.matches`` accepts any correct rounding at the precision printed.  That is the
        right rule for reading a published table and the wrong one for gating a generated one,
        and the difference is not academic.  Seven digits typed into this study's bound rows
        satisfied it while ``python -m tests.studies.evidence.document`` rewrote the same rows
        to four.  The gate was green, the committed document was not what the generator
        produces, and the next person to run the generator got a diff nobody asked for.
        Precision is the generator's decision alone now, and a study whose claim needs a
        longer one declares it in ``quoted_decimals`` rather than typing it into the table.
        """
        data = _artifacts(study.slug)
        wrong = []
        quoted = set()
        for row in pipe_table(study.document_path, MEASURED_COLUMNS, section=study.anchor):
            name = row["quantity"].strip("`")
            quoted.add(name)
            written = citation(study, name, data, render)
            if row["value"] != written:
                wrong.append(f"{name}: quoted {row['value']}, generator writes {written}")
        assert wrong == [], (
            "the measured table is not what `python -m tests.studies.evidence.document` "
            "writes:\n  " + "\n  ".join(wrong)
        )
        stale = sorted(set(study.quoted_decimals) - quoted)
        assert stale == [], (
            f"{study.slug} declares a quoted precision for {stale}, which its measured table "
            f"does not quote. A renamed quantity would silently drop the precision its claim "
            f"needs and leave this document passing"
        )

    def test_the_table_reaches_every_family_of_result(self, study: StudyRecord) -> None:
        """A measured table that quoted one artefact would leave the rest unchecked prose."""
        quoted = {
            row["quantity"].strip("`")
            for row in pipe_table(study.document_path, MEASURED_COLUMNS, section=study.anchor)
        }
        assert len(quoted) >= 8, f"only {len(quoted)} quantities are gated: {sorted(quoted)}"
        families = {_family(name) for name in quoted}
        required = {"performance", "properties"}
        if study.reference is not None:
            required.add("equivalence")
        missing = required - families
        assert missing == set(), f"nothing in the measured table comes from {sorted(missing)}"


#: Which artefact an aggregate quantity summarises, for the coverage check above.
_FAMILY = {
    "independent_tests": "performance",
    "subject_tests": "performance",
    "min_coverage": "performance",
    "max_se_ratio": "performance",
    "min_se_ratio": "performance",
    "max_standardized_bias": "performance",
    # A ladder cell's rejections split by the side of ``rho``, counted from the row file.
    "upward_rejections": "property_replicates",
    "mean_log_rho": "property_replicates",
    "sd_log_rho": "property_replicates",
    "downward_rejections": "property_replicates",
    "paired_tests": "equivalence",
    "max_rmse_ratio": "equivalence",
    "min_coverage_difference": "equivalence",
    "max_calibration_excess": "equivalence",
    "max_margin_utilization": "equivalence",
    "property_cells": "properties",
    # ``properties.csv`` columns of a study that records its targeting loop.
    "property_rows_nonconverged": "properties",
    "property_nonconverged_fits": "properties",
    "property_max_rounds": "properties",
    "max_targeting_displacement": "replicates",
    "median_targeting_displacement": "replicates",
    "score_audited_fits": "fit_diagnostics",
    "subject_score_failures": "fit_diagnostics",
    "reference_score_failures": "fit_diagnostics",
    "mean_oracle_se": "harness",
    "value_gain_": "harness",
    "boundary_disagreement_mean": "harness",
    "boundary_treated_share_mean": "harness",
    "cross_term_mean": "harness",
    "between_term_mean": "harness",
    # ``failures.csv``: zero for a study whose comparator never failed.
    "reference_failures": "failures",
    "subject_failures": "failures",
    "failure_rate": "failures",
    "mechanism_": "fit_diagnostics",
    # ``agreement.csv`` of a study that pairs replicate by replicate (``adaptive-iptw-pairing``).
    "agreement_keys": "agreement",
    "agreement_tight_bound": "agreement",
    "agreement_loose_bound": "agreement",
    "max_agreement_": "agreement",
    "max_initial_gap": "agreement",
}


#: Names that summarise no single artefact family: the study's own configuration, and the
#: descriptive counts read off ``summary.csv``.  Listed so that a new aggregate cannot be
#: added without either a family or a deliberate exemption.
_CONFIGURATION_QUANTITIES = frozenset({"replicates", "n"})


def _family(name: str) -> str:
    """Which artefact a quantity name comes from -- the reference form says so directly."""
    if "[" in name:
        return name.split("[", 1)[0]
    # Longest prefix first.  ``min_coverage`` is a prefix of ``min_coverage_difference``, and
    # first-match-wins on insertion order filed every equivalence bound under ``performance``.
    for prefix in sorted(_FAMILY, key=len, reverse=True):
        if name.startswith(prefix):
            return _FAMILY[prefix]
    return "other"


def _exempt(name: str) -> bool:
    """Configuration, a descriptive count of ``summary.csv`` rows, or a declared threshold.

    A ``margin:`` name resolves against the study's *declaration* rather than its artefacts,
    so it belongs to no artefact family by construction and must not be asked to count
    towards artefact coverage.  It is still gated: the quoted-value test resolves it like any
    other name, which is the whole point of naming a threshold instead of retyping it.

    A ``bound:`` name is exempt for the same reason and gated the same way.  It is an exact
    efficiency bound computed from the study's declared law, so no artefact produced it, and
    a study that publishes one still has to quote it in its measured table.
    """
    return (
        name in _CONFIGURATION_QUANTITIES
        or name.startswith("margin:")
        or name.startswith("bound:")
        or name.endswith("summary_cells")
        or "cells_with_" in name
    )


def _published_block(study: StudyRecord, name: str) -> list[str]:
    """The lines a study section publishes between one pair of generated sentinels."""
    document = study.document_path
    lines = document.read_text(encoding="utf-8").splitlines()
    start, stop = _section(lines, study.anchor, document)
    opening = _OPEN.format(name=name)
    head = next((index for index in range(start, stop) if lines[index].strip() == opening), None)
    assert head is not None, f"{study.slug}'s section carries no {opening}"
    tail = next((index for index in range(head + 1, stop) if lines[index].strip() == _CLOSE), None)
    assert tail is not None, f"{opening} is never closed"
    return lines[head + 1 : tail]


#: A number as a published cell prints it: fixed point or scientific notation.
_PRINTED_NUMBER = re.compile(r"-?\d+(?:\.(?P<fraction>\d+))?(?:e(?P<exponent>[+-]?\d+))?")


def _last_place(token: re.Match[str]) -> float | None:
    """One unit in the last printed place of ``token``, or ``None`` for an integer.

    An integer is a count, and a count that moves by one is a real change, so it has no
    tolerance.  A rounded quantity does: the same committed rows can print one last digit
    apart under two library versions, as ``3/800``'s ``-0.0037`` and ``-0.0038`` did across
    a pandas release.
    """
    fraction, exponent = token.group("fraction"), token.group("exponent")
    if fraction is None:
        return None
    return 10.0 ** (-len(fraction) + (int(exponent) if exponent else 0))


def _same_printed_table(published: list[str], rendered: list[str]) -> bool:
    """Whether two renderings of a table agree up to the last printed digit of a number.

    Text, counts, verdicts and each number's printed precision must match exactly.  A
    rounded number may differ from its rendering by one unit in its last printed place and
    no more: a version of a library may round a value that sits on a tie the other way,
    and that is not a change to the evidence.
    """
    if len(published) != len(rendered):
        return False
    for left, right in zip(published, rendered, strict=True):
        left_numbers = list(_PRINTED_NUMBER.finditer(left))
        right_numbers = list(_PRINTED_NUMBER.finditer(right))
        if _PRINTED_NUMBER.sub("#", left) != _PRINTED_NUMBER.sub("#", right):
            return False
        for a, b in zip(left_numbers, right_numbers, strict=True):
            if a.group(0) == b.group(0):
                continue
            unit = _last_place(a)
            if unit is None or _last_place(b) != unit:
                return False
            if abs(float(a.group(0)) - float(b.group(0))) > unit * (1.0 + 1e-9):
                return False
    return True


def test_the_partial_rerun_tables_track_the_record() -> None:
    study = STUDY_BY_SLUG["few-cluster-point-estimands"]
    columns = [
        "role",
        "cell",
        "withheld_draws",
        "requested_draws",
        "passed",
        "clusters",
        "all_draw_coverage",
        "shown_coverage",
        "all_draw_ci_lower",
    ]
    data = {
        "properties": pd.read_csv(
            study.artifact("properties.csv"), usecols=columns, float_precision="round_trip"
        )
    }
    published = _published_block(study, "replacement")
    assert published == _result_blocks(study, data)["replacement"]


@pytest.mark.parametrize("slug", sorted(RESULT_STUDIES))
def test_result_reading_tracks_the_record(slug: str) -> None:
    study = STUDY_BY_SLUG[slug]
    published = _published_block(study, "result")
    data = _artifacts(slug)
    shuffled = {key: data[key].iloc[::-1] for key in ("performance", "properties", "equivalence")}
    assert _same_printed_table(published, _result_blocks(study, {**data, **shuffled})["result"])
    primary = pd.read_csv(study.artifact("performance-tests.csv"))
    counts = [(int(hit), int(total)) for hit, total in re.findall(r"(\d+) of (\d+)", published[0])]
    assert counts[0] == (primary.passed.sum(), len(primary))
    props = pd.read_csv(study.artifact("properties.csv"))
    if not props.empty:
        assert not props.duplicated(["property", "cell"]).any()
        gated = props[props.role != "diagnostic"]
        assert counts[1] == ((gated.passed & gated.property_passed).sum(), len(gated))
    else:
        assert len(counts) == 1


def test_result_intervals_and_counts_follow_the_keyed_cell() -> None:
    study = STUDY_BY_SLUG["drtmle-one-wrong"]
    data = _artifacts(study.slug)
    props = data["properties"].copy()
    mask = (props.property == "one_wrong_inference") & (
        props.cell == "q_wrong_g_glm_cf__ate__conservative"
    )
    row = props[mask].iloc[0]
    published = _published_block(study, "result")
    line = next(line for line in published if line.startswith("| Cross-fitted GLM"))
    measured = study.document_path.read_text(encoding="utf-8").split("## Measured values")[1]
    for figure in (
        row.se_ratio,
        row.se_ratio_ci_lower,
        row.se_ratio_ci_upper,
        row.coverage,
        row.projected_se_ratio,
    ):
        assert render(figure) in line
    for field in (
        "se_ratio",
        "se_ratio_ci_lower",
        "se_ratio_ci_upper",
        "coverage",
        "projected_se_ratio",
    ):
        key = f"properties[{row.property}/{row.cell}]:{field}"
        assert f"`{key}` | {render(row[field])} |" in measured
    for field, delta in (("se_ratio_ci_upper", 0.01), ("nonconverged_fits", 1)):
        changed = props.copy()
        changed.loc[mask, field] += delta
        assert not _same_printed_table(
            published, _result_blocks(study, {**data, "properties": changed})["result"]
        )


def test_randomized_ate_reading_follows_the_verdict() -> None:
    study = STUDY_BY_SLUG["multi-arm-mar-drtmle"]
    data = _artifacts(study.slug)
    props = data["properties"].copy()
    mask = (props.property == "interval_calibration") & (props.cell == "ate__correctly_specified")
    row = props[mask].iloc[0]
    published = _published_block(study, "result")
    assert render(row.se_ratio_ci_lower) in " ".join(published)
    props.loc[mask, "passed"] = not row.passed
    changed = _result_blocks(study, {**data, "properties": props})["result"]
    assert changed[2:] != published[2:]


@pytest.mark.parametrize("slug", sorted(s for s in RESULT_STUDIES if s.startswith("case-control-")))
def test_case_control_ranges_include_passing_cells(slug: str) -> None:
    study = STUDY_BY_SLUG[slug]
    data = _artifacts(slug)
    primary = data["performance"].copy()
    published = " ".join(_published_block(study, "result"))
    for column in ("coverage", "se_ratio"):
        assert f"{render(primary[column].min())} to {render(primary[column].max())}" in published
    props = data["properties"]
    if not props.empty:
        for design in ("design_i_", "design_ii_"):
            group = props[
                (props.role == "positive") & props.cell.str.startswith("case_control_" + design)
            ]
            for column in ("coverage", "se_ratio"):
                assert (
                    f"{render(group[column].min())} to {render(group[column].max())}" in published
                )
        for suffix in ("noise_control", "shrunken_se_control"):
            subset = props[props.cell.str.endswith(suffix)]
            assert render(subset.se_ratio_ci_upper.max()) in published
            assert (
                f"{render(subset.se_ratio.min())} to {render(subset.se_ratio.max())}" in published
            )
        for row in props[~props.passed].itertuples():
            assert render(row.se_ratio_ci_upper) in published
        # A passing row can set a new maximum even if the set of misses stays fixed.
        changed_props = props.copy()
        index = group[group.passed].se_ratio.idxmin()
        changed_props.loc[index, "se_ratio"] = group.se_ratio.max() + 0.01
        summary = _result_blocks(study, {**data, "properties": changed_props})["result"]
        assert render(group.se_ratio.max() + 0.01) in " ".join(summary)
    primary.loc[primary[primary.passed].se_ratio.idxmin(), "se_ratio"] = (
        primary.se_ratio.max() + 0.01
    )
    changed = _result_blocks(study, {**data, "performance": primary})["result"]
    assert render(primary.se_ratio.max()) in " ".join(changed)


def _first_difference(published: list[str], rendered: list[str]) -> str:
    """The first published line that its rendering does not reproduce, beside the rendering."""
    for left, right in zip(published, rendered, strict=False):
        if not _same_printed_table([left], [right]):
            return f"published {left!r}, rendered {right!r}"
    return f"{len(published)} published lines against {len(rendered)} rendered"


def test_a_last_digit_tie_is_the_same_table_and_a_real_change_is_not() -> None:
    """The tolerance covers a rounding tie and nothing a reader would read as new evidence."""
    row = "| `or` | -2.211e-11 | 1.0000 | {coverage} | 34/34 | 0.0200 vs 0.0500 | {verdict} |"
    published = [row.format(coverage="0.0037", verdict="equivalent")]
    assert _same_printed_table(published, [row.format(coverage="0.0038", verdict="equivalent")])
    assert _same_printed_table(published, published)
    for changed in (
        row.format(coverage="0.0039", verdict="equivalent"),  # two places: a moved value
        row.format(coverage="0.00375", verdict="equivalent"),  # another precision
        row.format(coverage="0.0037", verdict="**not equivalent**"),  # a flipped verdict
        row.format(coverage="0.0037", verdict="equivalent").replace("34/34", "33/34"),
        row.format(coverage="0.0037", verdict="equivalent").replace("e-11", "e-10"),
    ):
        assert not _same_printed_table(published, [changed]), changed
    assert not _same_printed_table(published, published * 2)


def _agreement_result(row: Any) -> str:
    """How one committed paired verdict must read in the published table.

    Three renderings for three states.  Bold means "a claim came out false" everywhere in
    these documents, so an ``"underpowered"`` cell -- which made no claim -- is italic
    instead.  Written here rather than imported from the renderer on purpose: this check
    exists to disagree with the renderer, and sharing its function would make the two agree
    by construction.
    """
    conclusion = str(row.comparison_conclusion)
    if conclusion == "descriptive" or bool(row.passed):
        return conclusion
    return f"*{conclusion}*" if conclusion == "underpowered" else f"**{conclusion}**"


def _committed_property_result(row: Any) -> str:
    """How one committed property verdict must read in the published table.

    Two states and one non-state.  A gated row reads ``pass`` when it met its declared
    margin and ``**fail**`` when it did not.  A row of a reported family declares no margin,
    so it reads ``reported``: spelling it ``pass`` would use the word every gated row beside
    it uses to mean something this row never established.  Written here rather than imported
    from the renderer, for the reason :func:`_agreement_result` gives.
    """
    if str(row.role) == property_verdicts.DIAGNOSTIC_ROLE:
        return "reported"
    return "pass" if bool(row.passed) else "**fail**"


class TestThePublishedTestTables:
    """One documentation row per committed test, against the results it was rendered from.

    The measured-values table gates the numbers a study's prose quotes.  These gate the tables
    themselves.  Before them, a reader who wanted to know *which* tests a 34/34 counted had to
    open a CSV on GitHub; the count was published and the tests were not, so a row could pass its
    own arithmetic while saying nothing about what was actually run.
    """

    @pytest.mark.parametrize("name", sorted(GENERATED))
    def test_the_published_table_is_the_one_its_results_render(
        self, study: StudyRecord, name: str
    ) -> None:
        """Nothing between the sentinels is typed, so nothing between them can go stale."""
        if name == "agreement" and study.reference is None:
            pytest.skip("study declares no comparator")
        if name == "properties" and not study.property_cells:
            pytest.skip("study declares no property cell")
        published = _published_block(study, name)
        rendered = GENERATED[name](study, _artifacts(study.slug))
        assert _same_printed_table(published, rendered), (
            f"{study.slug}'s {name} table is not what its artefacts render. Run "
            f"`python -m tests.studies.evidence.document` rather than editing it by hand. "
            f"First difference: {_first_difference(published, rendered)}"
        )

    def test_generated_efficiency_language_requires_an_independent_bound(
        self, study: StudyRecord
    ) -> None:
        if not study.property_cells:
            pytest.skip("study declares no property cell")
        properties = _artifacts(study.slug)["properties"]
        columns = [name for name in properties if name.startswith("efficiency_")]
        has_bound = bool(columns) and bool(properties[columns].notna().any().any())
        rows = pipe_table(study.document_path, PROPERTY_COLUMNS, section=study.anchor)
        published = "\n".join(
            row[column]
            for row in rows
            for column in ("what was tested", "what must hold", "measured")
        ).casefold()
        assert _mentions_efficiency(published) == has_bound

    def test_a_study_without_a_comparator_publishes_no_agreement_table(
        self, study: StudyRecord
    ) -> None:
        """The absence has to be stated, because an empty table reads like a missing one."""
        if study.reference is not None:
            pytest.skip("study declares a comparator")
        assert study.artifact("equivalence.csv").exists()
        lines = study.document_path.read_text(encoding="utf-8").splitlines()
        start, stop = _section(lines, study.anchor, study.document_path)
        section = "\n".join(lines[start:stop])
        assert _OPEN.format(name="agreement") not in section, (
            f"{study.slug} has no comparator but its section carries an agreement block"
        )
        if study.comparator_state == "pending":
            assert PENDING_LABEL in section, (
                f"{study.slug}'s section must say {PENDING_LABEL!r} while its comparator runs "
                f"are pending"
            )
            cell = _grid()[study.name]["`cleverly` vs canonical"]
            assert "0/0" in cell and PENDING_LABEL in cell, (
                f"{study.slug}'s paired cell must read 0/0 with {PENDING_LABEL!r}"
            )
            return
        assert "no canonical implementation is compared" in section.casefold(), (
            f"{study.slug} must say in its own section that no comparator is claimed"
        )

    def test_a_study_without_property_cells_is_a_reporting_study_off_the_grid(
        self, study: StudyRecord
    ) -> None:
        """A study with no property cell and no reference has no grid row.

        Such a study still registers, publishes its verdicts under ``reporting`` and carries its
        own page.  :data:`GATED_OFF_GRID` names the exceptions, each with its reason.  A
        comparator-backed study with no property cell has a row, which
        ``test_a_comparator_backed_study_with_no_property_cells_has_a_row`` exercises.
        """
        if study.property_cells or study.reference is not None:
            pytest.skip("study is on the grid")
        expected = "gated" if study.slug in GATED_OFF_GRID else "reporting"
        assert study.publication_policy == expected, (
            f"{study.slug} declares no property cell, so it cannot gate a validation claim; "
            f"an exception is named in GATED_OFF_GRID with its reason"
        )
        assert study.name not in _grid(), (
            f"{study.slug} declares no property cell and is not a validation row, but the grid "
            f"lists it"
        )
        lines = study.document_path.read_text(encoding="utf-8").splitlines()
        start, stop = _section(lines, study.anchor, study.document_path)
        section = "\n".join(lines[start:stop])
        assert _OPEN.format(name="properties") not in section, (
            f"{study.slug} declares no property cell but its section carries a properties block"
        )

    def test_a_gated_off_grid_exception_is_still_one(self) -> None:
        """Each entry of :data:`GATED_OFF_GRID` is registered, off the grid, and gated.

        The list can only shrink: an entry whose study left the registry, reached the grid or
        became ``reporting`` fails until it is removed.
        """
        for slug, reason in GATED_OFF_GRID.items():
            study = STUDY_BY_SLUG.get(slug)
            assert study is not None, f"{slug} is not a registered study"
            assert not _on_the_grid(study), f"{slug} is on the grid; remove its entry"
            assert study.publication_policy == "gated", f"{slug} is reporting; remove its entry"
            assert reason.strip(), slug

    @pytest.mark.parametrize(
        ("name", "columns", "artifact", "keys"),
        [
            (
                "accuracy",
                ACCURACY_COLUMNS,
                "performance",
                ("scenario", "estimand", "implementation"),
            ),
            ("agreement", AGREEMENT_COLUMNS, "equivalence", ("scenario", "estimand")),
            ("properties", PROPERTY_COLUMNS, "properties", ("property", "cell")),
        ],
    )
    def test_every_published_result_is_the_committed_verdict(
        self,
        study: StudyRecord,
        name: str,
        columns: tuple[str, ...],
        artifact: str,
        keys: tuple[str, ...],
    ) -> None:
        """Read out of the document and compared with the CSV, not with the renderer.

        The test above would pass a renderer that printed every verdict as a pass, because it
        compares the document with that same renderer's output.  This one goes to the committed
        column instead, so the two checks fail for different reasons.
        """
        if name == "agreement" and study.reference is None:
            pytest.skip("study declares no comparator")
        if name == "properties" and not study.property_cells:
            pytest.skip("study declares no property cell")
        rows = pipe_table(study.document_path, columns, section=study.anchor)
        if name == "properties" and study.record_kind == "moments":
            # A moments record publishes one row per floor key of its floor table.
            keys = pd.read_csv(study.artifact("point-floors.csv"), keep_default_na=False)
            assert sorted(row["result"] for row in rows) == sorted(
                "reported" if int(unowned) == 0 else "**unowned red**" for unowned in keys.unowned
            ), f"{study.slug}'s key rows are not its committed floor table"
            return
        frame = _artifacts(study.slug)[artifact]
        assert len(rows) == len(frame), (
            f"{study.slug}'s {name} table publishes {len(rows)} rows against {len(frame)} "
            f"committed tests"
        )
        published = [row["result"] for row in rows]
        if name == "agreement":
            expected = [_agreement_result(row) for row in frame.itertuples()]
        elif name == "properties":
            expected = [_committed_property_result(row) for row in frame.itertuples()]
        else:
            # A failed truth row accepted as valid by a named exception reads as that, and only
            # that row; an exception whose row keeps an owner still reads as failed.  The label
            # is spelled out here, not imported from the renderer.
            accepted = {
                key.key
                for key in ACCEPTED_BY_EXCEPTION
                if key.slug == study.slug and key not in OWNERS
            }
            expected = [
                "pass"
                if bool(row.passed)
                else "accepted (named exception)"
                if f"{row.implementation}/{row.scenario}/{row.estimand}" in accepted
                else "**fail**"
                for row in frame.itertuples()
            ]
        assert sorted(published) == sorted(expected), (
            f"{study.slug}'s {name} results are not the committed ones"
        )

    def test_every_key_a_result_file_uses_has_a_description(self, study: StudyRecord) -> None:
        """The one hand-written column, required to cover every key that can reach a table."""
        data = _artifacts(study.slug)

        def scenario(key: str) -> str:
            return descriptions.scenario(key, slug=study.slug)

        def estimand(key: str) -> str:
            return descriptions.estimand(key, slug=study.slug)

        undescribed: list[str] = []
        for frame, resolvers in (
            (
                data["performance"],
                (
                    ("implementation", descriptions.implementation),
                    ("scenario", scenario),
                    ("estimand", estimand),
                ),
            ),
            (
                data["equivalence"],
                (("scenario", scenario), ("estimand", estimand)),
            ),
        ):
            for column, resolve in resolvers:
                for key in sorted(set(frame[column])):
                    try:
                        resolve(str(key))
                    except descriptions.Undescribed as absent:
                        undescribed.append(str(absent))
        # A moments record publishes its floor keys, whose words its renderer writes; only its
        # families must be described.
        published = (
            set()
            if study.record_kind == "moments"
            else {
                (str(row.property), str(row.cell), str(row.role))
                for row in data["properties"].itertuples()
            }
        )
        moment_families = (
            sorted(set(data["properties"]["property"])) if study.record_kind == "moments" else []
        )
        for name in moment_families:
            try:
                descriptions.claim(str(name))
            except descriptions.Undescribed as absent:
                undescribed.append(str(absent))
        for family, cell, role in sorted(published):
            try:
                descriptions.claim(family)
            except descriptions.Undescribed as absent:
                undescribed.append(str(absent))
            try:
                descriptions.cell(
                    family,
                    cell,
                    role=role,
                    nuisance_count=study.nuisance_count,
                    slug=study.slug,
                )
            except descriptions.Undescribed as absent:
                undescribed.append(str(absent))
        assert undescribed == [], (
            f"{study.slug} publishes rows whose meaning is undeclared:\n  "
            + "\n  ".join(sorted(set(undescribed)))
            + "\nAdd them to tests/studies/evidence/descriptions.py"
        )


#: Every ``margin:`` name :func:`~tests.studies.evidence.claims.thresholds` can publish, mapped
#: to the declaration it must equal.
#:
#: ``thresholds`` publishes a threshold under a name, and the study applies a constant.  The
#: assertions in
#: :meth:`TestTheQuantityVocabulary.test_every_declared_threshold_is_the_constant_the_study_applies`
#: join fourteen of the forty-five names.  The other thirty-one reached a study document with
#: nothing checking that the name and the constant were the same decision.  The gap is not
#: visible from either side: adding a family means editing ``claims.py`` and this module, and
#: forgetting the second edit publishes a margin nobody verifies rather than failing.
#:
#: A map rather than more branches, because the coverage test below reads it *both* ways.  A
#: name ``thresholds`` publishes and this map omits fails as an unchecked publication, and an
#: entry here that no study reaches fails as a dead resolver.  A new family therefore cannot be
#: added silently in either direction.
MARGIN_SOURCES: dict[str, Any] = {
    "margin:confidence_level": lambda s: s.margins.confidence_level,
    "margin:alpha": lambda s: s.margins.alpha,
    "margin:nominal_coverage": lambda s: 1.0 - s.margins.alpha,
    "margin:bootstrap_replicates": lambda s: float(s.margins.bootstrap_replicates),
    "margin:standardized_bias": lambda s: s.margins.standardized_bias,
    "margin:coverage_floor": lambda s: s.margins.coverage_floor,
    "margin:over_coverage_ceiling": lambda s: s.margins.over_coverage_ceiling,
    "margin:se_ratio_sanity_lower": lambda s: s.margins.se_ratio_sanity[0],
    "margin:se_ratio_sanity_upper": lambda s: s.margins.se_ratio_sanity[1],
    "margin:calibration_se_ratio_lower": lambda s: s.margins.calibration_se_ratio[0],
    "margin:calibration_se_ratio_upper": lambda s: s.margins.calibration_se_ratio[1],
    "margin:calibration_coverage_lower": lambda s: s.margins.calibration_coverage[0],
    "margin:calibration_coverage_upper": lambda s: s.margins.calibration_coverage[1],
    "margin:type_i_ceiling": lambda s: s.margins.alpha + s.margins.type_i_margin,
    "margin:paired_difference": lambda s: s.margins.paired_difference,
    "margin:rmse_noninferiority": lambda s: s.margins.rmse_noninferiority,
    "margin:coverage_noninferiority": lambda s: s.margins.coverage_noninferiority,
    "margin:calibration_noninferiority": lambda s: s.margins.calibration_noninferiority,
    "margin:minimum_power": lambda s: property_verdicts.MINIMUM_POWER,
    "margin:root_n_slope": lambda s: property_verdicts.ROOT_N_SLOPE,
    "margin:root_n_slope_lower": lambda s: (
        property_verdicts.ROOT_N_SLOPE - property_verdicts.ROOT_N_SLOPE_MARGIN
    ),
    "margin:root_n_slope_upper": lambda s: (
        property_verdicts.ROOT_N_SLOPE + property_verdicts.ROOT_N_SLOPE_MARGIN
    ),
    "margin:excluded_slope": lambda s: property_verdicts.EXCLUDED_SLOPE,
    "margin:overfit_se_floor": lambda s: property_verdicts.OVERFIT_SE_FLOOR,
    "margin:overfit_control_ceiling": lambda s: property_verdicts.OVERFIT_SE_CONTROL_CEILING,
    "margin:overfit_coverage_gain": lambda s: property_verdicts.OVERFIT_COVERAGE_GAIN,
    "margin:iid_control_se_ceiling": (
        lambda s: property_verdicts.CLUSTER_ROBUST_CONTROL_SE_CEILING
    ),
    "margin:clustered_coverage_gain": lambda s: property_verdicts.CLUSTERED_COVERAGE_GAIN,
    "margin:union_model_se_lower": lambda s: property_verdicts.UNION_MODEL_SE_BAND[0],
    "margin:union_model_se_upper": lambda s: property_verdicts.UNION_MODEL_SE_BAND[1],
    "margin:selector_rmse_ratio": lambda s: s.properties().SELECTOR_RMSE_RATIO,
    "margin:repeat_spread_ratio": lambda s: s.properties().MAX_REPEAT_SPREAD_RATIO,
    "margin:shrunken_se_factor": lambda s: s.properties().SHRUNKEN_SE_FACTOR,
    "margin:efficiency_ratio_lower": lambda s: s.properties().EFFICIENCY_RATIO_BAND[0],
    "margin:efficiency_ratio_upper": lambda s: s.properties().EFFICIENCY_RATIO_BAND[1],
    "margin:targeting_displacement": targeting_displacement,
    "margin:fold_locality_displacement": lambda s: s.properties().FOLD_LOCALITY_DISPLACEMENT,
    "margin:missingness_displacement": lambda s: s.properties().MISSINGNESS_DISPLACEMENT,
    "margin:response_mask_displacement": lambda s: s.properties().RESPONSE_MASK_DISPLACEMENT,
    "margin:correction_score_ratio": lambda s: s.properties().CORRECTION_SCORE_RATIO,
    "margin:uncorrected_score_floor": lambda s: s.properties().UNCORRECTED_SCORE_FLOOR,
    "margin:correction_displacement": lambda s: s.properties().CORRECTION_DISPLACEMENT,
    "margin:necessity_displacement": lambda s: s.properties().NECESSITY_DISPLACEMENT,
    "margin:witness_share": lambda s: s.properties().WITNESS_SHARE,
    "margin:unconverged_share": lambda s: s.properties().UNCONVERGED_SHARE,
    "margin:weight_displacement": lambda s: s.properties().WEIGHT_DISPLACEMENT,
    "margin:learner_weight_displacement": lambda s: s.properties().LEARNER_WEIGHT_DISPLACEMENT,
    "margin:categorical_probability_displacement": (
        lambda s: s.properties().CATEGORICAL_PROBABILITY_DISPLACEMENT
    ),
    "margin:projection_displacement": lambda s: s.properties().PROJECTION_DISPLACEMENT,
    "margin:policy_displacement": lambda s: s.properties().POLICY_DISPLACEMENT,
    "margin:inverse_displacement": lambda s: s.properties().INVERSE_DISPLACEMENT,
    "margin:preimage_displacement": lambda s: s.properties().PREIMAGE_DISPLACEMENT,
    "margin:recursion_displacement": lambda s: s.properties().RECURSION_DISPLACEMENT,
    # The record's declaration, not a runner constant: a study may declare the bound inline in
    # ``failure_bound`` without naming it in its runner module.
    "margin:subject_failure_bound": lambda s: float(s.failure_bound[s.implementation]),
    "margin:subject_failures_allowed": lambda s: float(failures.allowed(s, s.implementation)),
    "margin:reference_failure_bound": lambda s: float(s.failure_bound[s.reference]),
    "margin:reference_failures_allowed": lambda s: float(failures.allowed(s, s.reference)),
}


def test_no_margin_resolver_outlives_the_studies_that_reach_it() -> None:
    """Every entry in :data:`MARGIN_SOURCES` is exercised by a registered study.

    The other direction of the coverage claim.  A resolver nobody reaches is a rule that has
    left the register, and it would keep the map looking complete while checking nothing.
    """
    reached = {name for study in registered() for name in thresholds(study)}
    orphans = sorted(set(MARGIN_SOURCES) - reached)
    assert orphans == [], (
        f"MARGIN_SOURCES resolves {orphans}, which no registered study publishes. "
        f"Remove the entry, or restore the study that declared it"
    )


class TestTheQuantityVocabulary:
    """The name-to-artefact map, which one gate reads and nothing else checks."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("min_coverage", "performance"),
            ("min_coverage_ci_lower", "performance"),
            ("min_coverage_difference_lower", "equivalence"),
            ("properties[power/alternative]:rejection_rate", "properties"),
        ],
    )
    def test_a_longer_prefix_wins_over_a_shorter_one(self, name: str, expected: str) -> None:
        assert _family(name) == expected

    def test_every_published_margin_resolves_to_the_declaration_it_names(
        self, study: StudyRecord
    ) -> None:
        """No study publishes a threshold that nothing joins to the constant it names.

        The named assertions below reach fourteen of the forty-five margins, chosen as each
        family arrived.  This reaches all forty-five, by exhaustion rather than by another
        branch per family.

        What it catches is the wiring, in both directions.  ``margin:weight_displacement``
        pointed at ``TARGETING_DISPLACEMENT`` fails, because the resolver names the constant
        the key claims to publish.  A family added to ``claims.py`` with no entry in
        :data:`MARGIN_SOURCES` fails as an unchecked publication, which is the half that used
        to ship silently: adding one means editing two modules, and forgetting the second
        published a margin to a reader with nothing verifying it.

        What it does not catch is a constant *moving*, because both sides resolve it through
        the same name rather than against a literal.  That is deliberate and is the rule the
        ``selector_necessity`` comment in ``claims.py`` states: a literal on both sides is the
        same literal twice, and it decides nothing.
        """
        declared = thresholds(study)
        for name, published in sorted(declared.items()):
            if not name.startswith("margin:"):
                continue
            resolve = MARGIN_SOURCES.get(name)
            assert resolve is not None, (
                f"{study.slug} publishes {name}, which no entry in MARGIN_SOURCES resolves. "
                f"A margin a study document quotes with nothing joining it to the constant "
                f"the study applied is a rule the reader cannot check. Add the resolver"
            )
            assert published == resolve(study), (
                f"{study.slug} publishes {name} as {published}, but the declaration it names "
                f"is {resolve(study)}. One of the two moved without the other"
            )

    def test_every_declared_threshold_is_the_constant_the_study_applies(
        self, study: StudyRecord
    ) -> None:
        """The vocabulary must resolve to the declaration, not to a second copy of it.

        Before this, the rules were prose.  Moving ``MINIMUM_POWER`` or ``OVERFIT_SE_FLOOR``
        left a page asserting a threshold no study had applied, and the only gate over the
        published rules compared the renderer's literal against the page's -- the same
        literal on both sides.
        """
        declared = thresholds(study)
        margins = study.margins
        assert declared["margin:coverage_floor"] == margins.coverage_floor
        assert declared["margin:se_ratio_sanity_upper"] == margins.se_ratio_sanity[1]
        assert declared["margin:type_i_ceiling"] == margins.alpha + margins.type_i_margin
        assert declared["margin:minimum_power"] == property_verdicts.MINIMUM_POWER
        assert declared["margin:root_n_slope_lower"] == (
            property_verdicts.ROOT_N_SLOPE - property_verdicts.ROOT_N_SLOPE_MARGIN
        )
        if "crossfit_overfitting" in study.property_cells:
            assert declared["margin:overfit_se_floor"] == property_verdicts.OVERFIT_SE_FLOOR
            assert (
                declared["margin:overfit_control_ceiling"]
                == property_verdicts.OVERFIT_SE_CONTROL_CEILING
            )
            assert (
                declared["margin:overfit_coverage_gain"] == property_verdicts.OVERFIT_COVERAGE_GAIN
            )
        if "clustered_inference" in study.property_cells:
            assert (
                declared["margin:iid_control_se_ceiling"]
                == property_verdicts.CLUSTER_ROBUST_CONTROL_SE_CEILING
            )
            assert (
                declared["margin:clustered_coverage_gain"]
                == property_verdicts.CLUSTERED_COVERAGE_GAIN
            )
        if property_verdicts.UNION_MODEL_FAMILIES.intersection(study.property_cells):
            low, high = property_verdicts.UNION_MODEL_SE_BAND
            assert declared["margin:union_model_se_lower"] == low
            assert declared["margin:union_model_se_upper"] == high
        if "selector_necessity" in study.property_cells:
            selector = study.properties()
            assert declared["margin:selector_rmse_ratio"] == selector.SELECTOR_RMSE_RATIO
        if {"targeting_necessity", "stratum_targeting_necessity"} & (
            set(study.property_cells) - study.bias_row_families
        ):
            declaring = study.properties()
            necessity = getattr(declaring, "NECESSITY", None)
            if (
                isinstance(necessity, property_verdicts.Necessity)
                and necessity.family == "targeting_necessity"
            ):
                # The threshold the verdicts applied, whatever name the module also gives it.
                assert declared["margin:targeting_displacement"] == necessity.threshold
            if hasattr(declaring, "TARGETING_DISPLACEMENT"):
                assert declared["margin:targeting_displacement"] == declaring.TARGETING_DISPLACEMENT
        if "fold_locality" in study.property_cells:
            assert (
                declared["margin:fold_locality_displacement"]
                == study.properties().FOLD_LOCALITY_DISPLACEMENT
            )
        if "weight_necessity" in study.property_cells:
            assert declared["margin:weight_displacement"] == study.properties().WEIGHT_DISPLACEMENT
        if "learner_weight_necessity" in study.property_cells:
            assert (
                declared["margin:learner_weight_displacement"]
                == study.properties().LEARNER_WEIGHT_DISPLACEMENT
            )
        if "projection_necessity" in study.property_cells:
            assert (
                declared["margin:projection_displacement"]
                == study.properties().PROJECTION_DISPLACEMENT
            )
        if (
            "survival_recursion_necessity" in study.property_cells
            or "competing_risk_recursion_necessity" in study.property_cells
        ):
            assert (
                declared["margin:recursion_displacement"]
                == study.properties().RECURSION_DISPLACEMENT
            )
        if any(
            cell.endswith("noise_control")
            for cell in study.property_cells.get("interval_calibration", ())
        ):
            efficiency = study.properties()
            assert declared["margin:shrunken_se_factor"] == efficiency.SHRUNKEN_SE_FACTOR
            if study.calibration_efficiency_ratio:
                low, high = efficiency.EFFICIENCY_RATIO_BAND
                assert declared["margin:efficiency_ratio_lower"] == low
                assert declared["margin:efficiency_ratio_upper"] == high
        for estimand, deviation in study.efficiency_bounds.items():
            assert declared[f"bound:{estimand}_standard_error"] == deviation / math.sqrt(study.n)
        # And every one of them resolves through the same entry point a document quotes.
        for name, expected in declared.items():
            assert value(study, name, _artifacts(study.slug)) == expected

    def test_every_declared_threshold_is_published_in_the_study_s_own_table(
        self, study: StudyRecord
    ) -> None:
        """A rule the reader cannot see the number for is a rule they cannot check.

        Quoting the thresholds by name is what puts them under
        ``test_every_quoted_value_is_the_rounding_of_the_computed_one`` and under
        ``document.fill``, so moving a constant moves the published page instead of leaving
        it asserting a rule the study never applied.  Requiring every declared threshold to
        appear stops a new one from being added and quietly never shown.
        """
        quoted = {
            row["quantity"].strip("`")
            for row in pipe_table(study.document_path, MEASURED_COLUMNS, section=study.anchor)
        }
        missing = sorted(set(thresholds(study)) - quoted)
        assert missing == [], (
            f"{study.slug} declares {missing} but its section quotes none of them, so the "
            f"page states rules whose numbers nothing checks"
        )

    def test_every_declared_quantity_resolves_to_an_artefact_or_is_exempt(
        self, study: StudyRecord
    ) -> None:
        """A quantity with no family is invisible to the table-coverage gate below."""
        unresolved = [
            name for name in quantities(study) if _family(name) == "other" and not _exempt(name)
        ]
        assert unresolved == [], (
            f"{sorted(unresolved)} resolve to no artefact family, so quoting one of them would "
            f"count towards nothing in test_the_table_reaches_every_family_of_result"
        )


def _context(study: StudyRecord, rows: pd.DataFrame, summary: pd.DataFrame):
    return property_failures.module_context(study, rows, summary, {}, study.properties())


def _differential(study: StudyRecord, summary: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    return property_failures.differential(
        summary, _context(study, rows, summary), module=study.properties()
    )


class TestPropertyFailures:
    """RM39 part b2: the property failure records, their stamps and their accounting."""

    @pytest.fixture(autouse=True)
    def _rows(self, study: StudyRecord) -> None:
        _skip_a_moments_record(study)

    def test_the_property_failure_files_exist_together(self, study: StudyRecord) -> None:
        present = {
            study.artifact(name).exists()
            for name in (
                property_failures.PROPERTY_FAILURES,
                property_failures.PROPERTY_ACCOUNTING,
                property_failures.PROPERTY_WITNESSES,
            )
        }
        assert len(present) == 1

    def test_the_records_explain_every_gap_in_the_property_rows(self, study: StudyRecord) -> None:
        property_failures.reconcile(
            _property_columns(
                study,
                ("property", "cell", "replicate", "requested_replicates", "failed_replicates"),
            ),
            _property_records(study),
            derived=getattr(study.properties(), "DERIVED_CELLS", None),
        )

    def test_each_cell_is_stamped_with_its_record_count(self, study: StudyRecord) -> None:
        lost = property_failures.counts(_property_records(study))
        stamps = _property_columns(study, ("property", "cell", "failed_replicates")).groupby(
            ["property", "cell"], sort=True
        )["failed_replicates"]
        for (family, cell), values in stamps:
            assert set(values) == {lost.get((family, cell), 0)}, (family, cell)

    @pytest.mark.verification
    def test_the_property_failure_accounting_is_recomputed_from_the_rows_and_records(
        self, study: StudyRecord
    ) -> None:
        records = _property_records(study)
        committed = _property_accounting(study)
        if records is None:
            assert committed.empty
            return
        # A study with a verification budget is accounted on its verified cells, from the
        # records that name one of them.
        cells = _verified(study)
        if cells is not None:
            committed = verification.within(committed, cells)
            records = records.loc[
                records["scenarios"].map(
                    lambda names: any(
                        tuple(name.split("/", 1)) in cells for name in names.split(";")
                    )
                )
            ].reset_index(drop=True)
        recomputed = property_failures.property_accounting(
            _property_rows(study.slug),
            records,
            _complete_case_summary(study.slug),
            record=study,
            module=study.properties(),
            witnesses=property_failures.read_witnesses(
                study.artifact(property_failures.PROPERTY_WITNESSES)
            ),
            n_jobs=property_verdicts.verdict_threads(),
        )
        # The artifact is a CSV, so the recomputed frame is compared as the driver writes it
        # and as ``_property_accounting`` reads it back: an empty ``imputation`` reads as NaN.
        recomputed = pd.read_csv(
            io.StringIO(recomputed.to_csv(index=False)), keep_default_na=False, na_values=[""]
        )
        recomputed = _verified_part(study, recomputed)
        pd.testing.assert_frame_equal(
            committed, recomputed, check_dtype=False, check_exact=False, rtol=1e-12
        )

    def test_the_failure_bound_is_inside_its_range(self, study: StudyRecord) -> None:
        bound = float(study.properties().FAILURE_BOUND)
        assert 0.0 <= bound <= property_failures.MAXIMUM_BOUND

    def test_the_module_declares_its_informative_failure_witness(self, study: StudyRecord) -> None:
        """D3'f: the regeneration driver reads ``PROPERTY_WITNESS``, a draw-level statistic."""
        assert isinstance(study.properties().PROPERTY_WITNESS, replication.Witness)

    @pytest.mark.verification
    def test_each_se_ratio_candidate_at_no_loss_reproduces_the_published_ratio(
        self, study: StudyRecord
    ) -> None:
        """F18 for S4: the accounting's rows are on the scale the summary read.

        A row whose verdict reads every replicate of its own cell is compared.  A contraction
        rung publishes its ratio at a smaller verdict budget, so it is not.
        """
        rows = _property_rows(study.slug)
        summary = _complete_case_summary(study.slug)
        ctx = _context(study, rows, summary)
        varies = study.truth_varies_by_replicate
        shown_families = getattr(study.properties(), "SE_RATIO_SHOWN_FAMILIES", frozenset())
        wrong = []
        for _, row in summary.iterrows():
            if not math.isfinite(float(row.get("se_ratio", math.nan))):
                continue
            group = ctx.cell(str(row["property"]), str(row["cell"]))
            if group.empty or len(group) != int(row["replicates"]):
                continue
            if str(row["property"]) in shown_families:
                # The family's verdict reads the shown draws only: a withheld draw keeps its
                # row, not its estimate's spread.
                group = group.loc[property_failures.shown_mask(group)]
            ((_, frame), *_) = property_failures.se_ratio_sets(group, 0, truth_varies=varies)
            value = property_failures._se_ratio(frame, varies)
            if not math.isclose(value, float(row["se_ratio"]), rel_tol=1e-9):
                wrong.append((row["property"], row["cell"], value, row["se_ratio"]))
        assert wrong == []

    @pytest.mark.verification
    def test_each_paired_clause_reads_one_positive_and_one_control(
        self, study: StudyRecord
    ) -> None:
        """L4: an S7 pair group has one arm of each role, checked before any run needs it.

        The accounting reads the two arms only when a replicate is lost, so a group of the
        wrong shape would otherwise raise after every fit of a run.
        """
        rows = _property_rows(study.slug)
        summary = _complete_case_summary(study.slug)
        ctx = _context(study, rows, summary)
        module = study.properties()
        wrong = []
        for _, row in summary.iterrows():
            rule = property_failures.rule_for(str(row["property"]), module)
            if rule is None:
                continue
            for clause in rule.clauses:
                if clause.statistic != "S7" or not clause.applies(ctx, row):
                    continue
                if row["property"] == "contrast_interval":
                    # The comparator and the positive are two tails on the same fit.
                    from tests.studies.evidence.properties import mean_difference_interval
                    from tests.studies.evidence.seeds import stream_seed

                    assert row.cell == "thin_tilt" and row.role == "positive"
                    assert clause.name in {"reverse_above", "wald_above"}
                    pair = rows.loc[rows.cell == row.cell]
                    assert pair.replicate.is_unique and len(pair) == row.replicates
                    assert pair[[clause.name, "above"]].isin([0, 1]).all().all()
                    gain = mean_difference_interval(
                        (pair[clause.name] - pair.above).to_numpy(),
                        replicates=study.margins.bootstrap_replicates,
                        confidence_level=0.99,
                        seed=stream_seed(study, "paired", row.cell, clause.name),
                    )
                    assert gain.low == pytest.approx(row[clause.name], abs=1e-12)
                    continue
                assert clause.reads is not None
                cells = {cell for _, cell in clause.reads(ctx, row)}
                selected = summary.loc[
                    (summary["property"] == row["property"]) & summary["cell"].isin(cells)
                ]
                # A reported arm may share the group; the pair reads only the two roles.
                roles = sorted(
                    role
                    for role in selected["role"].astype(str)
                    if role != property_verdicts.DIAGNOSTIC_ROLE
                )
                if roles != ["control", "positive"]:
                    wrong.append((row["property"], row["cell"], roles))
        assert wrong == []

    @pytest.mark.verification
    def test_each_shared_rule_reproduces_the_committed_verdicts(self, study: StudyRecord) -> None:
        """Each rule read on the complete-case summary gives every target's published verdict."""
        summary = (
            _verified_part(study, pd.read_csv(study.artifact("properties.csv")))
            if _property_accounting(study).empty
            else _complete_case_summary(study.slug)
        )
        wrong = _differential(study, summary, _property_rows(study.slug))
        assert wrong.empty, wrong.to_string()


#: The ``(family, clause)`` pairs that may resolve to not accountable (rev 3 section 2, R3-1).
#: Each has a stated reason to have no candidate set, and a row of it that lost a replicate
#: is red at any bound.
NOT_ACCOUNTABLE_CLAUSES = frozenset(
    {
        ("natural_course_identity", "sup-norm identity"),
        ("static_reduction", "sup-norm identity"),
        ("correction_necessity", "closed score below the initial"),
        # ep-cate and ep-crr: a lost replicate of an ISE comparison has no candidate value.
        ("oracle_comparison", "oracle comparison bound"),
        # ep-assessment: a lost replicate of a refit-based reading has no candidate value.
        ("calibration", "assessment reading"),
        ("risk_comparison", "assessment reading"),
        # learned-regimen-fold-covariance: a lost attempt has no candidate value, because
        # whether it shows an interval is lost with its estimate and decides what a gate reads.
        ("primary", "coverage at or above 0.90"),
        ("primary", "bias inside a quarter of the spread"),
        ("primary", "se ratio in the sanity band"),
        ("calibration", "coverage in calibration band"),
        ("calibration", "se ratio in calibration band"),
        ("coverage", "coverage at or above the floor"),
        ("coverage", "se ratio in calibration band"),
        ("controls", "coverage without the covariance below the floor"),
        ("controls", "se ratio of the control above the band"),
        *(
            (family, clause)
            for family in ("primary", "calibration", "coverage", "controls")
            for clause in (
                "attempts without an interval at most 2%",
                "intervals with a fallback pair at most 2%",
            )
        ),
        # learner-assessment-point: each gated row reads a rule across cells, and a lost data
        # set has no candidate value the study can defend.
        ("learner_ladder", "separation of P-ins from P-ok at the top rung"),
        ("learner_ladder", "scaled-SE arithmetic"),
        (
            "learner_drift_tuning",
            "within-pipeline slope of the tool's Delta(1/2) on the study code's",
        ),
        # learner-assessment-dose: each gated row reads a binomial count
        # against a declared range or a pair of Clopper-Pearson intervals across cells, and a
        # lost data set has no candidate value the study can defend.
        ("dose_oracle", "G1 on D1__coverage"),
        ("dose_oracle", "G3 on D1__balance"),
        ("dose_oracle", "G7 on D1-C__coverage"),
        ("dose_oracle", "G8 on D1-C__balance"),
        ("dose_oracle", "C3 on D1__balance_right_at_a"),
        ("dose_oracle", "C5 on D1-C__coverage_all_rows"),
        ("dose_oracle", "C6 on D1-C__balance_rows"),
        ("dose_coverage", "G2 on Q-drop__coverage"),
        ("dose_coverage", "C1 on Q-drop__intercept"),
        ("dose_coverage", "C2 on Q-drop__restricted"),
        ("dose_balance", "G4 on Q-ratio-mis__balance"),
        ("dose_balance", "C4 on Q-ratio-mis__narrow"),
        ("dose_ladder", "G5' on Q-ok__scaled_top"),
        ("dose_ladder", "G5 on Q-ins__top"),
        ("dose_ladder", "G6 on Q-ins-C__top"),
        ("dose_ladder", "G9 on Q-ins-M__top"),
        # learner-assessment-families: as the dose study, each gated row reads a binomial count
        # against a declared range or a pilot cap, a pair of Clopper-Pearson intervals or an
        # exact identity across cells, and a lost data set has no candidate value to defend.
        ("families_oracle", "G1 on oracle-M__target"),
        ("families_oracle", "G5 on oracle-CS__target"),
        ("families_oracle", "G8 on oracle-L1__target"),
        ("families_history", "G2 on P-hdrop__history"),
        ("families_history", "G6 on P-gdrop-CS__history"),
        ("families_history", "G10 on P-gdrop-L1__history"),
        ("families_history", "G3a on P-hSL__family"),
        ("families_history", "G7a on P-gSL-CS__family"),
        ("families_history", "G11a on P-gSL-L1__family"),
        ("families_history", "K1 on P-hdrop__K1"),
        ("families_history", "K2 on P-hdrop__K2"),
        ("families_history", "K3 on P-gdrop-CS__K3"),
        ("families_history", "K4 on P-gdrop-CS__K4"),
        ("families_history", "K5 on P-gdrop-L1__K5"),
        ("families_history", "K5' on P-gdrop-L1__K5'"),
        ("families_history", "K6 on P-gdrop-L1__K6"),
        ("families_ladder", "G4 on P-ins-M__upward"),
        ("families_ladder", "G4' on P-ins-M__scaled"),
        # learner-assessment-longitudinal: as the dose study, each gated row reads a binomial
        # count against a declared range or cap, a pair of Clopper-Pearson intervals or an exact
        # identity across cells, and a lost data set has no candidate value to defend.
        ("longitudinal_balance", "G9 on P-rdrop__balance"),
        ("longitudinal_balance", "K5 on P-rdrop__K5"),
        ("longitudinal_balance_oracle", "G8 on oracle__balance"),
        ("longitudinal_balance_oracle", "K6 on oracle__K6"),
        ("longitudinal_coverage_oracle", "G6 on oracle__node"),
        ("longitudinal_density", "G7 on P-ddrop__density"),
        ("longitudinal_density", "K4 on P-ddrop__K4"),
        ("longitudinal_history", "G2 on P-gdrop__history"),
        ("longitudinal_history", "G3a on P-gSL__history"),
        ("longitudinal_history", "K1 on P-gdrop__K1"),
        ("longitudinal_history", "K2 on P-gdrop__K2"),
        ("longitudinal_history_oracle", "G1 on oracle__node"),
        ("longitudinal_ladder", "G10 on P-ins__upward"),
        ("longitudinal_ladder", "G10' on P-ins__scaled"),
        ("longitudinal_slope", "G4a on P-ok-SL__slope"),
        ("longitudinal_slope", "G4s on P-ok-SDR__slope"),
        ("longitudinal_slope", "G5 on P-overfit__slope"),
        ("longitudinal_slope", "K3 on P-overfit__K3"),
        # learner-assessment-reassignment: each rule reads a count over an arm's samples or
        # their mean bias, and a lost sample has no candidate value the study can defend.
        ("reassignment_rules", "G1 L1-1000 on L1-1000-P-mis__detect"),
        ("reassignment_rules", "G2 L1-1000 on L1-1000-P-ok2__false_alarm"),
        ("reassignment_rules", "G3 L1-1000 on L1-1000-P-qg__false_alarm"),
        ("reassignment_rules", "G4 L1-1000 on L1-1000-P-mis__keep"),
        ("reassignment_rules", "c1 L1-1000 on L1-1000-P-mis-main__c1"),
        ("reassignment_rules", "c2 L1-1000 on L1-1000-P-qg__plain_fail"),
        ("reassignment_rules", "G1 L1-4000 on L1-4000-P-mis__detect"),
        ("reassignment_rules", "G2 L1-4000 on L1-4000-P-ok2__false_alarm"),
        ("reassignment_rules", "G2 L1-4000 P-ok4 on L1-4000-P-ok4__false_alarm"),
        ("reassignment_rules", "G3 L1-4000 on L1-4000-P-qg__false_alarm"),
        ("reassignment_rules", "G4 L1-4000 on L1-4000-P-mis__keep"),
        ("reassignment_rules", "c1 L1-4000 on L1-4000-P-mis-main__c1"),
        ("reassignment_rules", "c2 L1-4000 on L1-4000-P-qg__plain_fail"),
        ("reassignment_rules", "B1 L2-4000 on L2-4000-P-mis__detect"),
        ("reassignment_rules", "B2 L2-4000 P-ok3 on L2-4000-P-ok3__false_alarm"),
        ("reassignment_rules", "B2 L2-4000 P-ok4 on L2-4000-P-ok4__false_alarm"),
        ("reassignment_rules", "B3 L2-4000 on L2-4000-P-qg__false_alarm"),
        ("reassignment_rules", "B4 L2-4000 on L2-4000-P-mis__keep"),
        ("reassignment_rules", "B5 L2-1000 on L2-1000-P-qg__false_alarm"),
        ("reassignment_rules", "c1 L2-4000 on L2-4000-P-mis-main__c1"),
        ("reassignment_rules", "S6 on L1-1000-P-ins__below"),
        # msm-cumulative-bound (X338): each gate counts draws by the rule's own decision, so a lost
        # draw has no candidate value to defend.
        ("msm_cumulative_bound", "the declared gates of msm-cumulative-bound on the cell"),
        # cumulative-bound-omission (X340): each gate pairs the two fits of a draw or reads the
        # draws that the rule withholds, so a lost pair has no candidate value to defend.
        (
            "cumulative_bound_omission",
            "the declared gates of cumulative-bound-omission on the cell",
        ),
        # cumulative-bound-rate (X164-F5): each gate reads a paired metric across arms, a
        # control's metric, a floor over the fits that show an interval, an exact identity or a
        # trigger count, and a lost fit has no candidate value the study can defend.
        ("cumulative_bound_rate", "the declared gates of cumulative-bound-rate on the cell"),
        # snmm-near-floor (X231): the gates pair the corrected and first-order curves of one fit
        # and bootstrap a root mean square, so a lost fit has no candidate value to defend.
        ("near_floor_calibration", "the declared gates of snmm-near-floor on the cell"),
        # snmm-clustered-thin (X318): the gates pair two references of one fit and bootstrap a root
        # mean square, so a lost fit has no candidate value to defend.
        ("clustered_thin_calibration", "the declared gates of snmm-clustered-thin on the cell"),
        # snmm-few-rows (X327): the gates read the withholding of every returned attempt, two rules
        # on one fit and a bootstrapped root mean square, so a lost fit has no value to defend.
        ("few_rows_calibration", "the declared gates of snmm-few-rows on the cell"),
        # clustered-arm-reference (X313): the gates read several rules on one fit, a bootstrapped
        # root mean square and a paired width, so a lost fit has no candidate value to defend.
        (
            "clustered_arm_calibration",
            "the declared gates of clustered-arm-reference on the cell",
        ),
        # projection-thin-cells (X319): the same, with the two curves of one fit.
        ("thin_projection_calibration", "the declared gates of projection-thin-cells on the cell"),
        # outcome-floor-targeting (X337): the same, with the floors of one sample.
        ("outcome_floor", "the declared gates of outcome-floor-targeting on the cell"),
        # replicate-thin-projections (X336): the same, with up to three curves of one fit.
        (
            "replicate_projection_calibration",
            "the declared gates of replicate-thin-projections on the cell",
        ),
        # working-model-few-events (X343): the gates read the withholding of every attempt and two readings
        # of one fit, so a lost fit has no candidate value to defend.
        *(
            (family, "the declared gates of working-model-few-events on the cell")
            for family in ("silent_outcome_rule", "thin_hazard_calibration")
        ),
    }
)

#: The property modules with no committed rows, which declare their cells but publish none.
UNCOMMITTED_MODULES: tuple[str, ...] = (
    "tests.studies.mtp_density_tails_properties",
    "tests.studies.replicate_weight_tmle_properties",
    "tests.studies.variable_importance_properties",
)


def _property_modules() -> list[Any]:
    """Every registered study's property module and every uncommitted one, once each."""
    import importlib

    modules = {study.properties().__name__: study.properties() for study in STUDIES}
    for name in UNCOMMITTED_MODULES:
        modules.setdefault(name, importlib.import_module(name))
    return [modules[name] for name in sorted(modules)]


def _verdict_families(module: Any) -> set[str]:
    """The families a module gives a verdict: declared non-diagnostic cells, and published ones."""
    families = {
        cell.property
        for cell in getattr(module, "declared_cells", tuple)()
        if cell.role != property_verdicts.DIAGNOSTIC_ROLE
    }
    for study in STUDIES:
        path = study.artifact("properties.csv")
        if study.properties() is module and path.exists():
            published = property_verdicts.read_property_table(study)
            families |= set(
                published.loc[published["role"] != property_verdicts.DIAGNOSTIC_ROLE, "property"]
            )
    return families


@pytest.mark.parametrize(
    ("configuration", "bound", "failures_recorded", "consistent"),
    [
        ({"property_failure_bound": 0.01}, 0.01, True, True),
        ({"property_failure_bound": 0.0}, 0.0, False, True),
        ({}, 0.01, False, True),
        ({"property_failure_bound": 0.0}, 0.01, False, False),
        ({"property_failure_bound": 0.01}, 0.0, True, False),
        ({}, 0.01, True, False),
    ],
)
def test_p36_the_manifest_bound_rule(
    configuration: dict[str, Any], bound: float, failures_recorded: bool, consistent: bool
) -> None:
    """P36: a key present and unequal fails, and failure files without the key fail."""
    assert (
        property_bound_consistent(configuration, bound, failures_recorded=failures_recorded)
        is consistent
    )


class TestDeclaredRules:
    """Rev 3 section 8: every verdict resolves to a declared rule, and the rule is checked."""

    def test_every_verdict_family_resolves_to_a_rule(self) -> None:
        missing = sorted(
            (module.__name__, family)
            for module in _property_modules()
            for family in _verdict_families(module)
            if property_failures.rule_for(family, module) is None
        )
        assert missing == [], "verdict families no declared rule restates"

    def test_only_the_stated_clauses_are_not_accountable(self) -> None:
        rules = [
            rule for module in _property_modules() for rule in getattr(module, "PROPERTY_RULES", ())
        ]
        found = {
            (family, clause.name)
            for rule in (*rules, *property_verdicts.FAMILY_RULES)
            for clause in rule.clauses
            if not clause.accountable
            for family in rule.families
        }
        assert found <= NOT_ACCOUNTABLE_CLAUSES, sorted(found - NOT_ACCOUNTABLE_CLAUSES)

    def test_a_module_that_writes_a_verdict_declares_its_rules(self) -> None:
        """L9: the check needs the declaration; the differential checks what it says."""
        undeclared = {
            module.__name__: property_failures.undeclared_verdict_writers(module)
            for module in _property_modules()
        }
        assert {name: found for name, found in undeclared.items() if found} == {}

    def test_every_verdict_writer_is_read_by_a_property_module(self) -> None:
        """A helper that writes a verdict for no property module escapes the check above."""
        reached = set().union(
            *(property_failures.verdict_writers(module.__name__) for module in _property_modules())
        )
        writers = {
            f"tests.studies.{path.stem}"
            for path in (ROOT / "tests" / "studies").glob("*.py")
            if property_failures.verdict_writes(path.read_text(encoding="utf-8"))
        }
        assert sorted(writers - reached) == []


class TestPropertyDifferential:
    """R3-2 fallback: the all-study differential runs as a CI job, never as a sample.

    ``tests/canonical/property_differential.py`` measured 5,892 cases, about 7,600 CPU-seconds
    and about 35 minutes on four workers, so it is the ``property-differential`` job of
    ``.github/workflows/ci.yml``.
    The fast tier checks that the job's parametrization lists every committed study and that
    its clause-binding witnesses name what exists.
    """

    @staticmethod
    def _job() -> Any:
        from tests.canonical import property_differential

        return property_differential

    @staticmethod
    def _perturbation_cases(job: Any) -> list[Any]:
        """The cases ``pytest_generate_tests`` gives the per-perturbation test of the job."""
        names, cases, _ = job.CASES["test_the_rules_agree_with_the_study_on_each_perturbation"]
        assert names == ("subject", "kind")
        return cases()

    def test_the_differential_lists_every_committed_study(self) -> None:
        job = self._job()
        committed = {
            study.slug
            for study in STUDIES
            if row_file_exists(study.artifact("property-replicates.parquet"))
        }
        parametrized = {value.values[0] for value in self._perturbation_cases(job)}
        assert parametrized == committed | set(job.SYNTHETIC_MODULES)
        assert set(UNCOMMITTED_MODULES) <= set(job.SYNTHETIC_MODULES)

    def test_the_differential_runs_every_perturbation(self) -> None:
        job = self._job()
        cases = [value.values for value in self._perturbation_cases(job)]
        kinds = {kind for _, kind in cases}
        # Every subject runs every kind, each on the worker group that judges it.
        assert len(cases) == len(set(cases)) == len(job.SUBJECTS) * len(kinds)
        expected = {
            *property_failures.PERTURBATIONS,
            *property_failures.binding_perturbations(),
        }
        assert kinds == expected
        assert {"contract", "pair_collapse", "affine"} <= kinds

    def test_a_change_runs_the_subjects_of_the_studies_it_edits(self) -> None:
        job = self._job()
        slug = "few-cluster-arm-means"
        rows = "tests/canonical/few_cluster_arm_means/property-replicates.part-001.parquet"
        assert job.changed_subjects([rows]) == (slug,)
        assert job.changed_subjects(["docs/index.md"], {slug}) == (slug,)
        # Every subject's own property module selects it, a synthetic one's included.
        for subject in job.SUBJECTS:
            source = f"{job.subject_of(subject)[0].__name__.replace('.', '/')}.py"
            assert subject in job.changed_subjects([source]), subject
        # So does every other module the study imports, whether or not its manifest records it.
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
        (pattern,) = re.findall(r"pattern='(.*)'", workflow)
        for study in STUDIES:
            own = ci_scope.own_paths(study)
            entries = [module_path(study.runner_module), module_path(study.properties_module)]
            reached = study_specific_imports(path for path in entries if path is not None)
            assert reached - ci_scope.SHARED_FILES <= set(own), study.slug
            # The `scope` job lets each of them through to the selection.
            assert all(re.match(pattern, path) for path in own), study.slug
        assert "canonical-tmle" in job.changed_subjects(["tests/studies/canonical_cvtmle.py"])
        # Code every study shares runs the whole differential on main, not on the pull request.
        shared = ["src/cleverly/inference/influence.py", "tests/studies/evidence/properties.py"]
        assert job.changed_subjects(shared) == ()
        assert job.changed_subjects(["tests/canonical/property_differential.py"]) == job.SUBJECTS

    def test_a_changed_binding_row_names_its_subject(self) -> None:
        job = self._job()
        header = "subject,property,clause,perturbation\n"
        before = header + "a,p,c,k1\nb,p,c,k1\nc,p,c,k1\n"
        after = header + "a,p,c,k1\nb,p,c,k2\nd,p,c,k1\n"
        assert job._moved_subjects(before, after, job.BINDING_COLUMNS) == {"b", "c", "d"}
        assert job._moved_subjects(before, before, job.BINDING_COLUMNS) == set()

    def test_the_parts_grow_with_the_selected_work(self, monkeypatch: pytest.MonkeyPatch) -> None:
        job = self._job()
        half = job.PART_SECONDS / 2
        monkeypatch.setattr(job, "group_costs", lambda: {"a#0": half, "a#1": half, "b#0": 1.0})
        assert [job.part_count(held) for held in ((), ("b",), ("a",), ("a", "b"))] == [0, 1, 1, 2]

    def test_the_named_subjects_are_the_ones_a_run_holds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        job = self._job()
        slug = "canonical-tmle"
        monkeypatch.setenv(job.SUBJECTS_ENV, slug)
        assert {value.values[0] for value in self._perturbation_cases(job)} == {slug}
        assert not job.part_of("weighted-tmle#0")
        # A misspelled subject would otherwise check nothing and pass.
        monkeypatch.setenv(job.SUBJECTS_ENV, "canonical-tmel")
        with pytest.raises(ValueError, match="names no subject"):
            job.selected()

    def test_selected_bindings_do_not_read_other_studies(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        job = self._job()
        slug = "canonical-tmle"
        monkeypatch.setenv(job.SUBJECTS_ENV, slug)
        monkeypatch.delenv(job.PART_ENV, raising=False)

        def shards(subject: str) -> int:
            assert subject == slug
            return 2

        monkeypatch.setattr(job, "shards", shards)
        reason = next(iter(job.SHARDED_REASONS)) + ": detail"
        rows = [(name, "family", "clause", reason) for name in (slug, "weighted-tmle")]
        monkeypatch.setattr(job, "_table", lambda *_: rows)
        assert [case.values[0] for case in job._witnesses()] == [rows[0]]
        assert [case.values for case in job._reasons()] == [(rows[0], 0), (rows[0], 1)]

    def test_the_ci_job_runs_these_checks_on_one_interpreter(self) -> None:
        """This file is in the ``once`` tier; ``test_sharding.py`` checks the row that runs it."""
        from tests import tiers

        assert tiers.tier_of(Path(__file__)) == "once"

    def test_each_binding_witness_names_what_exists(self) -> None:
        job = self._job()
        table = job.read_bindings()
        assert not table.duplicated(["subject", "property", "clause"]).any()
        searched = {
            *job.KINDS,
            *property_failures.targeted_perturbations(),
            *property_failures.composed_perturbations(),
        }
        for subject, family, clause, kind in table.itertuples(index=False, name=None):
            assert subject in job.SUBJECTS, subject
            module, _ = job.subject_of(subject)
            rule = property_failures.rule_for(family, module)
            assert rule is not None, (family, subject)
            rule.clause(clause)
            if kind.startswith("extra|"):
                assert kind.split("|")[2:4] != ["", ""], kind
            else:
                assert kind in searched or kind.startswith("coverage_role/"), kind

    def test_each_stated_binding_reason_names_what_exists(self) -> None:
        """M1: a reason names a subject, a clause of it, and a check of the job."""
        job = self._job()
        reasons = job.read_reasons()
        witnesses = job.read_bindings()
        keys = ["subject", "property", "clause"]
        assert not reasons.duplicated(keys).any()
        both = reasons.merge(witnesses, on=keys)
        assert both.empty, both.to_string()
        for subject, family, clause, why in reasons.itertuples(index=False, name=None):
            assert subject in job.SUBJECTS, subject
            module, _ = job.subject_of(subject)
            rule = property_failures.rule_for(family, module)
            assert rule is not None, (family, subject)
            rule.clause(clause)
            code, _, argument = why.partition(": ")
            assert code in job.REASON_CHECKS, why
            if code in {"implied by", "unmoved and bound by"}:
                rule.clause(argument)
            if code == "same module as":
                assert argument in job.SUBJECTS, argument
            if code == "unperturbed input":
                assert job.witness_frames(argument), argument


def _comparator_label_findings(
    rows: dict[str, dict[str, str]], studies: tuple[StudyRecord, ...]
) -> list[str]:
    """The studies whose `cleverly` vs canonical cell disagrees with ``reference is not None``.

    The cell starts with the label exactly when the study names a reference.  The label is a
    registry fact, so it is checked against the registry rather than re-read.
    """
    findings = []
    for study in studies:
        cell = rows[study.name]["`cleverly` vs canonical"]
        carries = COMPARATOR_LABEL in cell.casefold()
        if carries != (study.reference is not None) or (
            carries and not cell.startswith(COMPARATOR_LABEL)
        ):
            findings.append(study.slug)
    return findings


def _theory_cell_findings(
    rows: dict[str, dict[str, str]], studies: tuple[StudyRecord, ...]
) -> list[str]:
    """The listed studies with no property cell whose theory-properties cell lacks the 0/0 text."""
    return [
        study.slug
        for study in studies
        if _on_the_grid(study)
        and not study.property_cells
        and NO_PROPERTY_CELLS not in rows[study.name]["theory properties"]
    ]


def test_the_comparator_label_appears_exactly_when_the_study_names_a_reference() -> None:
    """Each grid row says "comparator-backed" when its study has a reference, and not otherwise."""
    assert _comparator_label_findings(_grid(), VALIDATION_STUDIES) == []
    assert any(study.reference is not None for study in VALIDATION_STUDIES)
    assert any(study.reference is None for study in VALIDATION_STUDIES)


@pytest.mark.parametrize("backed", [True, False], ids=["dropped-label", "added-label"])
def test_the_comparator_label_check_fails_when_a_cell_is_edited(backed: bool) -> None:
    """Mutation control: drop the label from one cell, or add it to a row with no comparator."""
    target = next(study for study in VALIDATION_STUDIES if (study.reference is not None) == backed)
    rows = {name: dict(row) for name, row in _grid().items()}
    cell = rows[target.name]["`cleverly` vs canonical"]
    rows[target.name]["`cleverly` vs canonical"] = (
        cell.removeprefix(f"{COMPARATOR_LABEL}: ") if backed else f"{COMPARATOR_LABEL}: {cell}"
    )
    assert _comparator_label_findings(rows, VALIDATION_STUDIES) == [target.slug]


def test_a_comparator_backed_study_with_no_property_cells_has_a_row() -> None:
    """The grid branch no real study takes: a reference and no property cell.

    The synthetic record keeps a real record's reference and comparison and drops its property
    cells.  The grid lists it, and its row reads zero cells with the reason.
    """
    real = next(study for study in STUDIES if study.reference is not None)
    synthetic = dataclasses.replace(
        real, name="a synthetic comparator-only method", property_cells={}
    )
    unbacked = dataclasses.replace(
        synthetic,
        reference=None,
        comparison=None,
        comparison_overrides={},
        failure_bound={synthetic.implementation: synthetic.failure_bound[synthetic.implementation]},
    )
    assert _on_the_grid(synthetic)
    assert not _on_the_grid(unbacked)
    row = {"theory properties": NO_PROPERTY_CELLS}
    assert _theory_cell_findings({synthetic.name: row}, (synthetic,)) == []
    stale = {"theory properties": "0/0 cells pass"}
    assert _theory_cell_findings({synthetic.name: stale}, (synthetic,)) == [synthetic.slug]
    assert _theory_cell_findings(_grid(), VALIDATION_STUDIES) == []


@pytest.mark.parametrize("study", STUDIES, ids=IDS)
def test_a_study_with_a_reference_declares_its_comparison_kind(study: StudyRecord) -> None:
    """The kind is declared exactly with a reference, compared or pending, and each override names a real row."""
    kinds = {"matching implementation", "different estimator", "related target"}
    if study.reference is None and study.pending_reference is None:
        assert study.comparison is None
        assert not study.comparison_overrides
        return
    assert study.comparison in kinds
    if study.reference is None:
        assert not study.comparison_overrides
        return
    assert set(study.comparison_overrides.values()) <= kinds
    frame = pd.read_csv(study.artifact("equivalence.csv"))
    rows = set(zip(frame["scenario"], frame["estimand"], strict=True))
    scenarios = {scenario for scenario, _ in rows}
    unmatched = []
    for key in study.comparison_overrides:
        scenario, _, estimand = key.partition(":")
        matched = scenario in scenarios if estimand == "*" else (scenario, estimand) in rows
        if not matched:
            unmatched.append(key)
    assert unmatched == [], (
        f"{study.slug}'s comparison_overrides keys match no equivalence row: {unmatched}"
    )


def test_a_record_requires_a_comparison_exactly_when_it_names_a_reference() -> None:
    """The registry refuses a reference with no kind, a kind with no reference, and a bad key."""
    backed = next(study for study in STUDIES if study.reference is not None)
    plain = next(study for study in STUDIES if study.reference is None)
    with pytest.raises(ValueError, match="comparison is required exactly when"):
        dataclasses.replace(backed, comparison=None)
    with pytest.raises(ValueError, match="comparison is required exactly when"):
        dataclasses.replace(plain, comparison="related target")
    with pytest.raises(ValueError, match="scenario:estimand"):
        dataclasses.replace(backed, comparison_overrides={"no-colon": "related target"})
    with pytest.raises(ValueError, match="comparison_overrides"):
        dataclasses.replace(backed, comparison_overrides={"a:b": "same thing"})
    one = dataclasses.replace(
        backed, comparison_overrides={"a:b": "related target", "c:*": "different estimator"}
    )
    assert one.comparison_kind("a", "b") == "related target"
    assert one.comparison_kind("c", "anything") == "different estimator"
    assert one.comparison_kind("d", "e") == backed.comparison


def test_a_record_names_only_declared_families_as_row_gated() -> None:
    """``bias_row_families`` is a subset of the declared property families."""
    record = next(study for study in STUDIES if study.slug == "long-horizon-ltmle")
    assert record.bias_row_families <= set(record.property_cells)
    with pytest.raises(ValueError, match="bias_row_families"):
        dataclasses.replace(
            record, bias_row_families=record.bias_row_families | {"selector_necessity"}
        )


def test_a_range_logit_interval_keeps_the_identity_inference_scale() -> None:
    # ``inference_scale`` is the scale of the row's standard error, not the interval rule: a
    # bounded mean forms a logit interval while its standard error and inference value stay on
    # the level scale, so writing ``interval_scale`` into the column would mislabel the row.
    from cleverly.inference import make_estimate

    curve = np.random.default_rng(0).normal(size=200)
    level = make_estimate(
        "ey1", 0.9, curve, n=200, rule_widened=False, scale="level", bounds=(0.0, 1.0)
    )
    assert level.interval_scale == "range_logit"
    assert level.interval_scale not in INFERENCE_SCALES
    assert level.inference_value == truth_on_inference_scale("ey1", level.psi, "identity")
    low, high = level.ci
    # The witness: the interval is not the symmetric Wald interval on the recorded error.
    assert not math.isclose(high - level.psi, level.psi - low, rel_tol=1e-3)
    ratio = make_estimate(
        "rr", 1.5, curve, n=200, rule_widened=False, scale="ratio", log_psi=math.log(1.5)
    )
    assert ratio.interval_scale == "log"
    assert ratio.inference_value == truth_on_inference_scale("rr", 1.5, "log")


def test_survival_absolute_tolerances_and_shift_replay() -> None:
    from tests.studies.evidence import document

    study = STUDY_BY_SLUG["point-treatment-survival"]
    data = load(study)
    accuracy = GENERATED["accuracy"](study, data)
    agreement = GENERATED["agreement"](study, data)
    target = "ate_regimen[arm1 vs arm0, relapse @ t=4]"
    line = next(x for x in accuracy if target in x and "`cleverly`" in x)
    assert "includes the null" in line
    assert "+0.003378" in line and "±0.005129" in line
    assert any(target in x and "±0.003077" in x for x in agreement)
    assert all("includes the null" not in x for x in accuracy if "death @ t=2" in x)
    ratio = load(STUDY_BY_SLUG["adaptive-iptw-pairing"])
    rr = ratio["performance"].query("estimand == 'rr'").iloc[0]
    truth = ratio["summary"].query("estimand == 'rr'").iloc[0].truth
    assert f"{math.log(truth):+.6f}" in document._target_context(
        "rr", truth, rr.bias_margin, rr.inference_scale
    )
    frame = read_rows(study.artifact("replicates.parquet"))
    subset = frame.loc[frame.estimand.str.endswith(", relapse @ t=4]")]
    for delta in (0.0, -0.0028, -0.010):
        shifted = subset.copy()
        for prefix, factor in (
            ("ate_regimen", 1.0),
            ("cif_regimen[arm0", -0.5),
            ("cif_regimen[arm1", 0.5),
        ):
            selected = (shifted.implementation == "cleverly") & shifted.estimand.str.startswith(
                prefix
            )
            shifted.loc[selected, ["estimate", "inference_estimate", "ci_lower", "ci_upper"]] += (
                factor * delta
            )
        shifted["covered"] = shifted.truth.between(shifted.ci_lower, shifted.ci_upper).astype(int)
        summary = summarize(shifted)
        perf = independent_performance_tests(shifted, record=study, n_jobs=1)
        pair = equivalence(shifted, summary, perf, record=study, n_jobs=1)
        assert len(perf) == 6 and len(pair) == 3
        assert bool(perf.passed.all() and pair.passed.all()) == (delta != -0.010)
        mean = summary.loc[
            (summary.implementation == "cleverly") & (summary.estimand == target), "mean_estimate"
        ].item()
        assert (mean > 0) == (delta == 0)


@pytest.mark.parametrize(
    "slug",
    [
        "point-treatment-survival",
        "point-treatment-survival-crossfit",
        "point-treatment-survival-policies",
        "point-survival-hazard",
    ],
)
def test_published_calibration_endpoints_follow_the_positive_rule(
    slug: str, tmp_path: Path
) -> None:
    from dataclasses import replace

    from tests.studies.evidence.document import fill
    from tests.studies.evidence.inference import Interval

    study = STUDY_BY_SLUG[slug]
    table = load(study)["properties"]
    positive = table.loc[
        (table.property == "interval_calibration") & (table.role == "positive") & table.passed
    ].iloc[[0]]
    page = study.document_path.read_text(encoding="utf8")
    draft = tmp_path / study.document_path.name
    stale = re.sub(
        r"(?m)^(\| `margin:calibration_(?:coverage|se_ratio)_(?:lower|upper)` \| [^|]+\| ).*",
        r"\1No cell of this study reads it |",
        page,
    )
    draft.write_text(stale, encoding="utf8")
    fill(replace(study, document=str(draft)))
    assert draft.read_text(encoding="utf8") == page
    for metric in ("coverage", "se_ratio"):
        for side, offset in (("lower", -0.01), ("upper", 0.01)):
            endpoint = f"margin:calibration_{metric}_{side}"
            line = next(x for x in page.splitlines() if endpoint in x)
            assert "No cell" not in line
            readers = {"interval_calibration"} | (
                {"clustered_inference"} & set(study.property_cells)
                if metric == "se_ratio"
                else {"clustered_inference", "simultaneous_coverage"} & set(study.property_cells)
            )
            assert set(re.findall(r"`([a-z_]+)`", line.rsplit(" | ", 1)[1])) == readers
            if "simultaneous_coverage" in readers:
                band = table.loc[
                    (table.property == "simultaneous_coverage") & (table.role == "positive")
                ].copy()
                assert band.passed.all()
                band[f"coverage_ci_{side}"] = thresholds(study)[endpoint] + offset
                property_verdicts.simultaneous_coverage_verdicts(band, margins=study.margins)
                assert not band.passed.any()
            if "clustered_inference" in readers:
                ends = {"se_ratio": [0.98, 1.02], "coverage": [0.95, 0.96]}
                rule = property_verdicts._clustered_positive_rule
                assert rule(*(Interval(*pair) for pair in ends.values()), study.margins)
                ends[metric][side == "upper"] = thresholds(study)[endpoint] + offset
                assert not rule(*(Interval(*pair) for pair in ends.values()), study.margins)
            changed = positive.copy()
            changed[f"{metric}_ci_{side}"] = thresholds(study)[endpoint] + offset
            property_verdicts.calibration_verdicts(
                changed,
                margins=study.margins,
                efficiency_band=study.properties().EFFICIENCY_RATIO_BAND,
            )
            assert not changed.passed.item()
    unused = STUDY_BY_SLUG["clustered-few-cluster-tmle"]
    assert "interval_calibration" not in unused.property_cells
    assert any(
        "margin:calibration_coverage_lower" in line and "No cell" in line
        for line in unused.document_path.read_text(encoding="utf8").splitlines()
    )


def test_clustered_captions_identify_the_scored_levels() -> None:
    from tests.studies import longitudinal_incremental_dropout_properties as ipsi
    from tests.studies import point_survival_properties as survival

    def caption(slug: str, key: str) -> str:
        return descriptions.cell("clustered_inference", key, slug=slug)[0]

    assert survival.LABELS["clustered_t5"][2] == survival.common.risk_name("arm0", 5)
    assert "in-sample LTMLE" in caption("point-treatment-survival", "clustered_t5__cluster_robust")
    assert ipsi.MEAN_X2.startswith("ey_regimen") and ipsi.N_FOLDS == 5
    assert "five-fold longitudinal IPSI" in caption(
        "longitudinal-incremental-dropout", "mean_x2__cluster_robust"
    )
    assert "C-TMLE0" in caption("ctmle-derivative", "cluster_robust")
    assert "ATE" in caption("clustered-unequal-cvtmle", "cluster_robust")
    assert "single-fold" in caption("point-survival-curve", "clustered_t5__cluster_robust")


def test_categorical_calibration_reports_working_regressions() -> None:
    from tests.studies import canonical_longitudinal_mtp as mtp
    from tests.studies.longitudinal_mtp_common import CATEGORICAL_LAW as law
    from tests.studies.longitudinal_mtp_common import _minus_one

    q = law.q[:, 0, :, 0]
    odds = q / (1 - q)
    assert odds[0, 0] * odds[1, 1] / (odds[0, 1] * odds[1, 0]) == pytest.approx(16 / 17)
    continuation = (law.g2[:, :2] * law.q[:, :2, :, [_minus_one(i) for i in range(6)]]).sum(axis=-1)
    p = law.p_l2[:, :2]
    means = (1 - p) * continuation[:, :, 0] + p * continuation[:, :, 1]
    assert np.diff(np.diff(means, axis=1), axis=0).item() == pytest.approx(0.001)
    assert [
        type(x).__name__ for x in mtp._learners(mtp.CATEGORICAL, pd.DataFrame(), "primary")
    ] == ["QuasiBinomialGLM", "LinearRegression", "CellProbabilities"]
    tested, required = descriptions.cell(
        "interval_calibration",
        "categorical_mtp__correctly_specified",
        slug=mtp.STUDY.slug,
        exact_efficiency=True,
    )
    assert "logistic" in tested and "linear" in tested and "efficiency" in required


def test_cumulative_bound_learner_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.studies import cumulative_bound_rate as bound

    def capture(*args: Any, **settings: Any) -> Any:
        return SimpleNamespace(fit=lambda *args, **kwargs: settings)

    monkeypatch.setattr(bound, "_estimator", lambda name: capture)
    page = STUDY_BY_SLUG["cumulative-bound-rate"].document_path.read_text(encoding="utf8")
    configuration = json.loads(bound.STUDY.artifact("manifest.json").read_text(encoding="utf8"))[
        "configuration"
    ]
    for model in ("ltmle", "sdr"):
        for folds in (1, 5):
            settings = bound.fit(model, pd.DataFrame(), "ref", folds, 0)
            assert str(settings["g_bounds"]) == configuration["arms"]["ref"]
            assert f"max_iter={settings['outcome_learner'].max_iter}" in configuration["fit"]
            assert all(
                type(settings[role + "_learner"]).__name__ == "LogisticRegression"
                for role in ("outcome", "treatment", "censoring")
            )
            assert type(settings["pseudo_learner"]).__name__ == "LinearRegression"
    for line in (
        next(x for x in page.splitlines() if x.startswith("| fits |")),
        descriptions.implementation("cleverly-cumulative-bound-rate"),
    ):
        assert "logistic" in line and "linear" in line


def test_arm_floor_evidence_and_status() -> None:
    from dataclasses import replace

    from cleverly._inference_status import POINT_ESTIMAND_FLOORS
    from cleverly._support import CLUSTER_COUNT, range_reason
    from cleverly._support_rows import CLUSTER_COUNTS, POINT_ROWS
    from cleverly.inference.cluster import effective_clusters, unmeasured_estimand_status

    page = (
        (ROOT / "docs/technical-reference/inference.md")
        .read_text(encoding="utf8")
        .split("### Few clusters")[1]
        .split("### ")[0]
    )
    for name in ("few-cluster-arm-means", "few-cluster-point-estimands"):
        assert f"method-evidence/{name}.md" in page
        table = pd.read_csv(STUDY_BY_SLUG[name].artifact("properties.csv"))
        for fit in ("in_sample", "stacked", "fold_evaluated"):
            family = f"tmle_{fit}"
            for arm in ("ey0", "ey1"):
                prefix = family + "_estimated-" + ("plain-" if name.endswith("estimands") else "")
                assert table.loc[
                    table.cell == f"{prefix}{arm}__equal10__j30__t_reference", "passed"
                ].item()
            floor = POINT_ESTIMAND_FLOORS[family, "arm_mean"]
            minimum = CLUSTER_COUNTS[f"T11.{fit}"]
            key = next(row.key for row in POINT_ROWS if row.id == f"T11.{fit}")
            for step in (-1, 0, 1):
                effective = effective_clusters(np.arange(floor + step))
                status = unmeasured_estimand_status("influence_curve", effective, floor=floor)
                assert (status == "influence_curve") == (step >= 0)
                reason = range_reason(replace(key, options=((CLUSTER_COUNT, minimum + step),)), key)
                assert (reason is None) == (step >= 0)
                if reason:
                    assert str(minimum) in reason and str(minimum + step) in reason


def test_cluster_ratio_examples_distinguish_variance_records() -> None:
    page = (ROOT / "docs/technical-reference/inference.md").read_text(encoding="utf8")
    # Cluster mass summary.json (all draws) and the fixed and conditional
    # X151-F6 ATT summaries (raw.point by historical and public variance).
    for commit, values in (
        ("a8e33bfe5456", (1.073415934081993, 1.1749032920660147)),
        (
            "e42b72ba",
            (1.1443454283241747, 1.2798127744588343, 1.0378796281844267, 1.3561283816892828),
        ),
    ):
        (paragraph,) = (block for block in page.split("\n\n") if commit in block)
        assert re.findall(r"\b1\.\d{3}\b", paragraph) == [f"{value:.3f}" for value in values]
