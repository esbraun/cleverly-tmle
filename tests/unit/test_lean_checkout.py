"""``.lean-checkout`` leaves out row data only, and evidence is never written from a partial record.

Each guard has a witness: a repository that leaves a study file out must be refused, and the same
repository with the file back must pass.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.studies.evidence.checkout import omitted, refuse_partial
from tests.studies.evidence.registry import ROOT

PROFILE = ROOT / ".lean-checkout"

#: What a lean checkout may leave out of ``tests/``: row data, by suffix.
ROW_DATA = (".gz", ".parquet", ".jsonl", ".csv")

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
    under_tests = {name for name in left_out if name.startswith("tests/")}
    assert under_tests, "the profile leaves nothing out"
    assert {name for name in under_tests if not name.endswith(ROW_DATA)} == set()
    assert {name.split("/")[0] for name in left_out} <= {"tests", "p0", "p0b", "p0c", "reviews"}


def test_a_lean_checkout_stays_small(split: tuple[frozenset[str], frozenset[str]]) -> None:
    kept, _ = split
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


def test_the_manifest_writer_and_the_driver_refuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mutation control: with either call removed, this test fails."""
    from tests.canonical import regenerate
    from tests.studies import canonical_tmle
    from tests.studies.evidence import manifest

    def refuse(directory: Path) -> None:
        raise RuntimeError(f"partial {directory.name}")

    monkeypatch.setattr(regenerate, "refuse_partial", refuse)
    monkeypatch.setattr(manifest, "refuse_partial", refuse)
    record = canonical_tmle.STUDY
    with pytest.raises(RuntimeError, match=f"partial {record.artifacts.name}"):
        manifest.write_manifest(Path("unused.json"), record, ())
    with pytest.raises(RuntimeError, match="partial here"):
        regenerate.main(canonical_tmle, canonical_tmle, here=Path("here"))
