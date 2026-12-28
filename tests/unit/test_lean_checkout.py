"""``.lean-checkout`` leaves out row data only, and evidence is never written from a partial record.

Each guard has a witness: a repository that leaves a study file out must be refused, and the same
repository with the file back must pass.
"""

from __future__ import annotations

import fnmatch
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from tests.studies.evidence.checkout import omitted, refuse_partial
from tests.studies.evidence.registry import ROOT

PROFILE = ROOT / ".lean-checkout"

#: What a lean checkout may leave out: row data. A ``.csv`` is a summary table unless its name is
#: one of the last two.
ROW_DATA = ("*.gz", "*.parquet", "*.jsonl", "settle.csv", "*replicates*.csv")

#: A lean checkout past this size is not lean. It held 0.42 GB when the profile was written; the
#: largest new row files need a pattern before the total reaches the limit.
SIZE_LIMIT = 0.6e9


def _git(root: Path, *arguments: str, stdin: str | None = None) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout


@pytest.fixture(scope="module")
def split() -> tuple[frozenset[str], frozenset[str]]:
    """The tracked files a lean checkout keeps, and those it leaves out."""
    tracked = _git(ROOT, "ls-files", "-z")
    try:
        kept = _git(
            ROOT,
            *("sparse-checkout", "check-rules", "--no-cone", "-z"),
            *("--rules-file", str(PROFILE)),
            stdin=tracked,
        )
    except subprocess.CalledProcessError as error:
        pytest.skip(f"git before 2.41 has no `sparse-checkout check-rules`: {error.stderr}")
    names = frozenset(filter(None, kept.split("\0")))
    return names, frozenset(filter(None, tracked.split("\0"))) - names


def test_the_profile_leaves_out_row_data_only(
    split: tuple[frozenset[str], frozenset[str]],
) -> None:
    _, left_out = split
    assert left_out, "the profile leaves nothing out"
    others = {
        name
        for name in left_out
        if not any(fnmatch.fnmatchcase(Path(name).name, pattern) for pattern in ROW_DATA)
    }
    assert others == set()


def test_a_lean_checkout_stays_small(split: tuple[frozenset[str], frozenset[str]]) -> None:
    kept, _ = split
    if omitted(ROOT):
        pytest.skip("a lean checkout cannot measure the files it leaves out")
    sizes = {name: (ROOT / name).stat().st_size for name in kept if (ROOT / name).exists()}
    largest = sorted(sizes, key=sizes.__getitem__, reverse=True)[:5]
    assert sum(sizes.values()) < SIZE_LIMIT, (
        f"add a pattern to {PROFILE.name} for the row data among {largest}"
    )


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A repository whose sparse checkout leaves out one study's rows."""
    for name in ("a/rows.parquet", "a/summary.csv", "b/summary.csv"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("1\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false")
    _git(tmp_path, *identity, "commit", "-q", "-m", "rows")
    _git(tmp_path, "sparse-checkout", "set", "--no-cone", "/*", "!*.parquet")
    return tmp_path


def test_a_partial_study_is_refused_until_its_data_is_back(repository: Path) -> None:
    study = repository / "a"
    assert not (study / "rows.parquet").exists()
    assert omitted(study, root=repository) == ("a/rows.parquet",)
    with pytest.raises(RuntimeError, match="git sparse-checkout add") as refusal:
        refuse_partial(study, root=repository)
    refuse_partial(repository / "b", root=repository)

    # The command the refusal prints is the one that works.
    pattern = str(refusal.value).rsplit("'", 2)[1]
    _git(repository, "sparse-checkout", "add", pattern)
    assert (study / "rows.parquet").exists()
    refuse_partial(study, root=repository)


def test_a_full_checkout_and_an_outside_directory_omit_nothing(
    repository: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    outside = tmp_path_factory.mktemp("outside")
    assert omitted(outside, root=repository) == ()
    assert omitted(outside, root=outside) == ()
    _git(repository, "sparse-checkout", "disable")
    assert omitted(repository, root=repository) == ()


def test_a_list_of_studies_keeps_one_whose_rows_are_left_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Dropping it would pass a check of every study without that study."""
    from tests.studies.evidence import manifest

    path = tmp_path / "property-replicates.parquet"
    for names, expected in (
        ((), False),
        (("a/replicates.parquet",), False),
        (("a/property-replicates.parquet",), True),
        (("a/property-replicates.part-001.parquet",), True),
    ):
        left_out = {tmp_path: names}
        monkeypatch.setattr(manifest, "omitted", left_out.__getitem__)
        assert manifest.row_file_committed(path) is expected


def test_the_differential_lists_a_study_whose_rows_are_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The list is built at import, which must work in a lean checkout and drop no study."""
    from tests.canonical import property_differential
    from tests.studies import canonical_tmle
    from tests.studies.evidence import checkout, manifest

    record = canonical_tmle.STUDY
    rows = record.artifact("property-replicates.parquet")
    parts_on_disk = manifest.row_parts

    def left_out(directory: Path, *, root: Path = ROOT) -> tuple[str, ...]:
        return (rows.relative_to(ROOT).as_posix(),) if directory == rows.parent else ()

    def parts(path: Path) -> list[Path]:
        return [rows.with_name("left-out.parquet")] if path == rows else parts_on_disk(path)

    for module in (checkout, manifest):
        monkeypatch.setattr(module, "omitted", left_out)
    monkeypatch.setattr(manifest, "row_parts", parts)
    # The witness: the predicate for a single file refuses here, so the list cannot use it.
    with pytest.raises(RuntimeError, match="git sparse-checkout add"):
        manifest.row_file_exists(rows)
    spec = importlib.util.spec_from_file_location(
        "property_differential_in_a_lean_checkout", property_differential.__file__
    )
    assert spec is not None and spec.loader is not None
    fresh = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, fresh)
    spec.loader.exec_module(fresh)
    assert record.slug in fresh.SUBJECTS


def test_an_unanswered_question_is_refused(repository: Path) -> None:
    """Git that cannot read the repository must not read as a full checkout."""
    (repository / ".git" / "HEAD").unlink()
    with pytest.raises(RuntimeError, match="git cannot say"):
        refuse_partial(repository / "a", root=repository)


def test_every_evidence_writer_refuses(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The mutation control: with any one call removed, this test fails."""
    from tests.canonical import regenerate
    from tests.studies import canonical_tmle
    from tests.studies.evidence import document, manifest

    def refuse(directory: Path) -> None:
        raise RuntimeError(f"partial {directory.name}")

    for module in (regenerate, manifest, document):
        monkeypatch.setattr(module, "refuse_partial", refuse)
    record = canonical_tmle.STUDY
    with pytest.raises(RuntimeError, match=f"partial {record.artifacts.name}"):
        manifest.write_manifest(tmp_path / "manifest.json", record, ())
    with pytest.raises(RuntimeError, match=f"partial {record.artifacts.name}"):
        document.fill(record)
    with pytest.raises(RuntimeError, match=f"partial {tmp_path.name}"):
        manifest.row_file_exists(tmp_path / "replicates.parquet")
    with pytest.raises(RuntimeError, match=f"partial {tmp_path.name}"):
        regenerate.main(canonical_tmle, canonical_tmle, here=tmp_path)
