"""The pull request check that refuses a merge while the row is on hold (``row-hold.yml``)."""

from __future__ import annotations

import base64
import io
import urllib.error
import urllib.request
from email.message import Message
from typing import Any

import pytest

from scripts import check_row_hold
from scripts.check_row_hold import PLANS, api, check, hold_of, main, refresh, row_ids, rows_of

HELD = "---\ntitle: T\nstatus: s\nhold: replan first\nowner: o\n---\n\n## Log\n"
FREE = "---\ntitle: T\nstatus: s\nowner: o\n---\n\n## Log\n\n- 2026-12-24: x\nhold: old text\n"


def _pull(
    number: int, title: str, ref: str = "topic", body: str | None = None, sha: str = "a"
) -> dict[str, Any]:
    return {"number": number, "title": title, "head": {"ref": ref, "sha": sha}, "body": body}


def _error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.github.com/x", code, "", Message(), io.BytesIO())


class _GitHub:
    """Answers the calls the check makes, and records what it writes."""

    def __init__(
        self,
        pulls: list[dict[str, Any]],
        rows: dict[str, str],
        runs: dict[str, dict[str, Any]] | None = None,
        refused: tuple[str, ...] = (),
        visible: bool = True,
    ) -> None:
        self.pulls, self.rows, self.runs = pulls, rows, runs or {}
        self.refused, self.visible = refused, visible
        self.written: list[str] = []

    def __call__(self, path: str, method: str = "GET") -> Any:
        if method == "POST":
            if path in self.refused:
                raise _error(403)
            self.written.append(path)
            return {}
        if path == f"repos/{PLANS}/contents/rows":
            return [] if self.visible else None
        if path.startswith(f"repos/{PLANS}/contents/rows/"):
            text = self.rows.get(path.split("/")[-2])
            return text and {"content": base64.encodebytes(text.encode()).decode()}
        if "/actions/workflows/row-hold.yml/runs?" in path:
            assert "event=pull_request" in path
            run = self.runs.get(path.split("head_sha=")[1].split("&")[0])
            return {"workflow_runs": [run] if run else []}
        if "/pulls?" in path:
            return self.pulls if path.endswith("&page=1") else []
        number = int(path.rsplit("/", 1)[1])
        return next((p for p in self.pulls if p["number"] == number), None)


def test_a_row_id_is_read_as_titles_and_branches_write_it() -> None:
    assert row_ids("X315: fix, codex/x315-variance, (X9), Fix-21 and f44") == [
        "X315",
        "X9",
        "Fix-21",
        "F44",
    ]
    assert row_ids("X151-F5 and x151-f7") == ["X151"]
    assert row_ids("AX315 max3 0x12 claude/project-thread-x4r7hq") == []


def test_the_row_line_counts_only_when_title_and_branch_name_no_row() -> None:
    assert rows_of(_pull(1, "X1 Fix it", body="Row: X2")) == ["X1"]
    assert rows_of(_pull(1, "Fix it", ref="codex/x3-fix", body="Row: X2")) == ["X3"]
    assert rows_of(_pull(1, "Fix it", body="Cites X9.\r\nRow: X2\r\n")) == ["X2"]
    assert rows_of(_pull(1, "Fix it", body="Cites X9.\nRow: none")) == []
    assert rows_of(_pull(1, "Fix it", body="Cites X9.")) is None
    assert rows_of(_pull(1, "Fix it", body="Row: to be decided")) is None
    assert rows_of(_pull(1, "Fix it", body="<!-- An example:\nRow: none -->\nRow:")) is None
    assert rows_of(_pull(1, "Fix it")) is None


def test_only_a_filled_hold_line_in_the_header_holds() -> None:
    assert hold_of(HELD) == "replan first"
    assert hold_of(FREE) == ""
    assert hold_of(HELD.replace("replan first", "")) == ""


@pytest.mark.parametrize(
    ("title", "code"),
    [("X1 Fix it", 1), ("X2 Fix it", 0), ("X3 Closed row", 0), ("X3 closed, X1 held", 1)],
)
def test_the_check_fails_a_held_row_only(
    title: str, code: int, capsys: pytest.CaptureFixture[str]
) -> None:
    github = _GitHub([_pull(7, title)], {"X1": HELD, "X2": FREE})
    assert check("o/r", 7, github) == code
    assert ("X1 is on hold: replan first" in capsys.readouterr().out) == bool(code)


def test_a_pull_request_that_names_no_row_fails_until_it_says_so() -> None:
    assert check("o/r", 7, _GitHub([_pull(7, "Fix it")], {})) == 1
    assert check("o/r", 7, _GitHub([_pull(7, "Fix it", body="Row: none")], {})) == 0


def test_a_file_with_windows_line_ends_still_holds() -> None:
    assert check("o/r", 7, _GitHub([_pull(7, "X1")], {"X1": HELD.replace("\n", "\r\n")})) == 1


def test_what_cannot_be_read_does_not_pass() -> None:
    with pytest.raises(SystemExit, match="Cannot read pull request"):
        check("o/r", 7, _GitHub([], {}))
    with pytest.raises(SystemExit, match="Cannot read the rows"):
        check("o/r", 7, _GitHub([_pull(7, "X1")], {"X2": FREE}, visible=False))


def test_only_a_missing_resource_reads_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    codes: list[int] = []

    def answer(*_: Any, **__: Any) -> io.BytesIO:
        if codes:
            raise _error(codes.pop(0))
        return io.BytesIO(b'{"ok": 1}')

    def unreachable(*_: Any, **__: Any) -> None:
        raise OSError("down")

    monkeypatch.setenv("GH_TOKEN", "t")
    monkeypatch.setattr(urllib.request, "urlopen", answer)
    monkeypatch.setattr(check_row_hold.time, "sleep", lambda _: None)
    codes[:] = [404]
    assert api("x") is None
    codes[:] = [502, 502]
    assert api("x") == {"ok": 1}
    monkeypatch.setattr(urllib.request, "urlopen", unreachable)
    with pytest.raises(OSError, match="down"):
        api("x")
    monkeypatch.setattr(urllib.request, "urlopen", answer)
    for failure in ([403], [502, 502, 502]):
        codes[:] = failure
        with pytest.raises(urllib.error.HTTPError):
            api("x")


def test_the_command_returns_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    github = _GitHub([_pull(7, "X1"), _pull(8, "X2")], {"X1": HELD, "X2": FREE})
    monkeypatch.setattr(check_row_hold, "api", github)
    assert [main(["--pr", "7"]), main(["--pr", "8"]), main(["--refresh"])] == [1, 0, 1]


def _run(number: int, conclusion: str | None) -> dict[str, Any]:
    status = "completed" if conclusion else "in_progress"
    return {"id": number, "status": status, "conclusion": conclusion}


def test_the_refresh_reruns_only_the_results_that_are_out_of_date() -> None:
    pulls = [
        _pull(1, "X1 now held", sha="s1"),
        _pull(2, "X1 known", sha="s2"),
        _pull(3, "X2 now clear", sha="s3"),
        _pull(4, "X2 known", sha="s4"),
        _pull(5, "X1 still running", sha="s5"),
        _pull(6, "X2 without a run", sha="s6"),
        _pull(7, "Names no row", sha="s7"),
    ]
    runs = {
        "s1": _run(11, "success"),
        "s2": _run(12, "failure"),
        "s3": _run(13, "failure"),
        "s4": _run(14, "success"),
        "s5": _run(15, None),
        "s7": _run(17, "failure"),
    }
    github = _GitHub(pulls, {"X1": HELD, "X2": FREE}, runs)
    first, second = "repos/o/r/actions/runs/11/rerun", "repos/o/r/actions/runs/13/rerun"
    assert refresh("o/r", github) == 0
    assert github.written == [first, second]

    refused = _GitHub(pulls, github.rows, runs, refused=(first,))
    assert refresh("o/r", refused) == 1
    assert refused.written == [second]


def test_the_refresh_fails_on_a_held_pull_request_without_a_check() -> None:
    assert refresh("o/r", _GitHub([_pull(1, "X1")], {"X1": HELD})) == 1
