"""What ``ci.yml`` runs for a draft, a labelled pull request, a study change and a failed lookup.

The scripts of the workflow run here with a stub ``git`` and ``gh``. The expressions GitHub
evaluates itself cannot, so those are read from the file.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
CI = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="the scripts need bash")


def _job(name: str) -> str:
    """The body of one job, up to the next key or comment at its indent."""
    return re.split(r"\n  (?=\S)", CI.split(f"\n  {name}:\n", 1)[1])[0]


def _script(job: str, step: str) -> str:
    """The ``run: |`` block of a step, as the runner's shell gets it."""
    (body,) = (part for part in re.split(r"\n      - ", _job(job)) if f"name: {step}\n" in part)
    return textwrap.dedent(body.split("run: |\n", 1)[1])


def _run(script: str, tmp_path: Path, **environment: str) -> subprocess.CompletedProcess[str]:
    """``script`` under ``bash -e``, as GitHub runs it, with stubs first on the path."""
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    git = 'if [ "$1" = diff ]; then [ -z "$DIFF_FAILS" ] || exit 1; echo "$CHANGED"; else echo base0; fi'
    for name, body in {"git": git, "gh": 'echo "$FULL_RUNS"'}.items():
        (stubs / name).write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        (stubs / name).chmod(0o755)
    output = tmp_path / "output"
    output.write_text("", encoding="utf-8")
    return subprocess.run(
        ["bash", "-e", "-c", script],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={
            "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_OUTPUT": str(output),
            **environment,
        },
    )


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        (
            {"CHANGED": "src/cleverly/study.py"},
            {"run": "true", "full": "false", "property": "false"},
        ),
        (
            {"CHANGED": "tests/canonical/ltmle/properties.csv"},
            {"run": "true", "full": "false", "property": "true", "base": "base0"},
        ),
        ({"DRAFT": "true", "CHANGED": "tests/a.py"}, {"run": "false"}),
        ({"LABELLED_FULL": "true"}, {"run": "true", "full": "true", "property": "true"}),
        ({"DRAFT": "true", "LABELLED_FULL": "true"}, {"run": "false"}),
        ({"EVENT": "schedule", "FULL_RUNS": "0"}, {"run": "true", "full": "true"}),
        ({"EVENT": "schedule", "FULL_RUNS": "1"}, {"run": "false"}),
        ({"EVENT": "push", "FULL_RUNS": "1"}, {"run": "true", "full": "false"}),
        ({"EVENT": "push", "FULL_RUNS": "0"}, {"run": "false"}),
        ({"EVENT": "workflow_dispatch", "PROFILE": "full"}, {"full": "true", "property": "true"}),
    ],
    ids=[
        "library-change",
        "study-change",
        "draft",
        "labelled",
        "labelled-draft",
        "schedule",
        "schedule-already-run",
        "push",
        "push-without-a-recent-full-run",
        "by-hand",
    ],
)
def test_an_event_decides_the_profile(
    event: dict[str, str], expected: dict[str, str], tmp_path: Path
) -> None:
    script = _script("scope", "Decide the profile and whether the change can edit a study")
    environment = {"EVENT": "pull_request", "DRAFT": "false", "LABELLED_FULL": "false", **event}
    done = _run(script, tmp_path, BASE_REF="main", SHA="sha", RUN_ID="1", REPO="o/r", **environment)
    assert done.returncode == 0, done.stderr
    lines = (tmp_path / "output").read_text(encoding="utf-8").splitlines()
    decided = dict(line.split("=", 1) for line in lines)
    assert {name: decided[name] for name in expected} == expected


def test_a_failed_diff_fails_the_step_rather_than_skip_the_differential(tmp_path: Path) -> None:
    script = _script("scope", "Decide the profile and whether the change can edit a study")
    done = _run(script, tmp_path, EVENT="pull_request", BASE_REF="main", DIFF_FAILS="1")
    assert done.returncode != 0
    assert (tmp_path / "output").read_text(encoding="utf-8") == ""


@pytest.mark.parametrize(
    ("scoped", "selected", "parts", "result", "passes"),
    [
        ("true", "success", "[1, 2]", "success", True),
        ("true", "success", "[1, 2]", "failure", False),
        ("true", "success", "[1, 2]", "skipped", False),
        ("true", "success", "[1, 2]", "cancelled", False),
        ("true", "success", "[]", "skipped", True),
        ("true", "failure", "", "skipped", False),
        ("true", "failure", "[]", "skipped", False),
        ("false", "skipped", "", "skipped", True),
    ],
)
def test_the_differential_check_passes_only_when_every_part_did(
    scoped: str, selected: str, parts: str, result: str, passes: bool, tmp_path: Path
) -> None:
    script = _script("property-differential-verdict", "Every part of the differential passed")
    done = _run(script, tmp_path, SCOPED=scoped, SCOPE_RESULT=selected, PARTS=parts, RESULT=result)
    assert (done.returncode == 0) is passes, done.stderr


def test_the_differential_runs_the_selected_subjects_and_cannot_hang() -> None:
    select, job = _job("property-scope"), _job("property-differential")
    condition = re.search(r"\n    if: (.*)", select)
    assert condition is not None
    for output in ("run", "property"):
        assert f"needs.scope.outputs.{output} == 'true'" in condition.group(1)
    assert "property_differential --every" in select
    assert "property_differential --scope" in select
    assert "needs.property-scope.outputs.parts != '[]'" in job
    assert "${{ needs.property-scope.outputs.subjects }}" in job
    assert "tests/canonical/property_differential.py" in job
    assert re.search(r"\n    timeout-minutes: \d+", job)


def test_a_draft_is_never_named_or_started_as_a_full_run() -> None:
    """The label workflow reads a run's name, so a draft's empty run must not say ``full``."""
    name = " ".join(CI.split("\nrun-name:", 1)[1].split("\npermissions:", 1)[0].split())
    assert (
        "(!github.event.pull_request.draft "
        "&& contains(github.event.pull_request.labels.*.name, 'full-ci'))" in name
    )
    assert "ci ${{" in name
    label = (WORKFLOWS / "full-ci-label.yml").read_text(encoding="utf-8")
    condition = " ".join(label.split("    if: >-", 1)[1].split("runs-on:", 1)[0].split())
    assert "&& !github.event.pull_request.draft" in condition
    assert 'startswith("ci full")' in label
