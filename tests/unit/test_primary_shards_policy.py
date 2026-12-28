"""A merge at the commit that moves a study from ``gated`` to ``reporting`` (:mod:`tests.canonical.primary_shards`)."""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.canonical import primary_shards
from tests.canonical import regenerate as driver
from tests.studies import outcome_floor_targeting as study

RUNNER = "tests/studies/outcome_floor_targeting.py"
LAW = "tests/studies/outcome_floor_targeting_law.py"
OWN = "tests/canonical/outcome_floor_targeting/gates.csv"
GATED = 'STUDY = Record(\n    n=5,\n    publication_policy="gated",\n)\n'
REPORTING = GATED.replace("gated", "reporting")


class Repository:
    """A repository of one runner and one library file, with a commit for each state."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.git("init", "-q")
        self.first = self.commit({RUNNER: GATED, "src/library.py": "x = 1\n"})

    def git(self, *arguments: str) -> str:
        identity = (
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.org",
            "-c",
            "commit.gpgsign=false",
        )
        done = subprocess.run(
            ["git", *identity, *arguments], cwd=self.root, check=True, capture_output=True, text=True
        )  # fmt: skip
        return done.stdout.strip()

    def commit(self, files: dict[str, str]) -> str:
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "state")
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repository:
    root = tmp_path / "tree"
    root.mkdir()
    made = Repository(root)
    monkeypatch.setattr(
        driver, "_git_bytes",
        lambda *arguments: (made.git(*arguments) + "\n").encode("utf-8"),
    )  # fmt: skip
    return made


def _record(policy: str) -> Any:
    return dataclasses.replace(study.STUDY, publication_policy=policy)


@pytest.mark.parametrize(
    ("files", "policy", "refusal"),
    [
        ({RUNNER: REPORTING}, "reporting", None),
        ({RUNNER: REPORTING, "tests/unit/test_new.py": "\n"}, "reporting", None),
        ({RUNNER: REPORTING, "src/library.py": "x = 2\n"}, "reporting", "src/library.py changed"),
        ({RUNNER: REPORTING.replace("5", "6")}, "reporting", "more than its policy"),
        (
            {
                RUNNER: REPORTING,
                "docs/page.md": "",
                "tests/tiers.py": "",
                "tests/diagnostics/tool.py": "",
                "tests/canonical/other_study/rows.csv": "",
            },
            "reporting",
            None,
        ),
        ({RUNNER: REPORTING, "uv.lock": ""}, "reporting", "uv.lock changed"),
        (
            {RUNNER: REPORTING, "tests/diagnostics/rm18_shared.py": ""},
            "reporting",
            "tests/diagnostics/rm18_shared.py changed",
        ),
        ({RUNNER: REPORTING, LAW: ""}, "reporting", "_law.py changed"),
        (
            {RUNNER: REPORTING, "tests/canonical/regenerate.py": ""},
            "reporting",
            "regenerate.py changed",
        ),
        ({RUNNER: REPORTING, OWN: ""}, "reporting", "gates.csv changed"),
        ({"tests/unit/test_new.py": "\n"}, "reporting", "more than its policy"),
        ({RUNNER: REPORTING}, "gated", "not under the reporting policy"),
    ],
)
def test_only_a_move_of_the_policy_is_accepted(
    repository: Repository, files: dict[str, str], policy: str, refusal: str | None
) -> None:
    head = repository.commit(files)
    reasons = primary_shards.policy_change(_record(policy), repository.first, head)
    assert reasons == [] if refusal is None else refusal in reasons[0]


def test_a_move_back_to_gated_is_refused(repository: Repository) -> None:
    reporting = repository.commit({RUNNER: REPORTING})
    gated = repository.commit({RUNNER: GATED})
    assert primary_shards.policy_change(_record("gated"), reporting, gated)
    assert primary_shards.policy_change(_record("reporting"), reporting, gated)


@pytest.mark.parametrize("change", [None, "versions", "declaration", "head"])
def test_the_merge_takes_the_gated_shards_and_no_others(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str | None
) -> None:
    head = repository.commit({RUNNER: REPORTING})
    record = _record("reporting")
    stand_in = SimpleNamespace(STUDY=record, PRIMARY_REPLICATES=2, PRIMARY_N=record.n)
    run = primary_shards.PrimaryShards(stand_in, SimpleNamespace(), tmp_path, lambda argv: None)  # type: ignore[arg-type]
    monkeypatch.setattr(
        primary_shards.PrimaryShards, "checkpoint_files",
        lambda self, replicates, shard, *, properties: [Path(f"{i}") for i in ((1, 2) if shard is None else (shard[0],))],
    )  # fmt: skip

    def key(policy: str, commit: str, versions: str = "1") -> dict[str, Any]:
        declared = dataclasses.replace(run.run_record(2, record.n), publication_policy=policy)
        return {
            "declaration": driver.declaration_hash(declared),
            "git": {"clean": True, "head": commit},
            "n": record.n,
            "replicates": 2,
            "versions": {"numpy": versions},
        }

    ran = key("gated", repository.first, "2" if change == "versions" else "1")
    if change == "declaration":
        ran["declaration"] = "0" * 64
    folders = []
    for index in (1, 2):
        folder = tmp_path / f"s{index}"
        (folder / primary_shards.SHARD_CHECKPOINTS).mkdir(parents=True)
        (folder / primary_shards.SHARD_CHECKPOINTS / f"{index}").write_text("row")
        other = change == "head" and index == 2
        stamp = {
            "head": head if other else repository.first,
            "key": driver.digest(ran), "run_key": driver.canonical(ran), "complete": True,
            "declared": True, "shard": f"{index}/2", "index": index, "total": 2,
        }  # fmt: skip
        (folder / primary_shards.SHARD_FILE).write_text(json.dumps(stamp))
        folders.append(folder)
    reasons = run.merge_refusals(folders, key("reporting", head), 2, declared=True)
    if change is None:
        assert reasons == []
    elif change == "head":
        assert "different commits" in reasons[0]
    else:
        assert f"['{change}']" in reasons[0]
