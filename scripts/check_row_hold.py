"""Fail a pull request whose audit row is on hold in the planning repository.

An open row there has a ``rows/<ID>/row.md`` file. A review that finds a blocker adds a ``hold:``
line to its header, and no pull request of that row merges until the line is gone.

``python scripts/check_row_hold.py --pr N`` checks one pull request. ``--refresh`` runs that check
again on every open pull request whose last result no longer matches, because a hold can be
set or cleared without a push here. Both read GitHub with the token in ``GH_TOKEN``.

The refresh finds a result by its head commit, so of two pull requests that share one it sees
only the newest run.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

PLANS = "esbraun/cleverly-beta-plans"
WORKFLOW = "row-hold.yml"

#: A row ID as titles and branches write it: ``X315``, ``x315-variance``, ``Fix-21``, ``F44``. The
#: ``F5`` of ``X151-F5`` is a finding of row X151, not a row.
ROW_ID = re.compile(r"(?<![A-Za-z0-9])(X|Fix-|(?<![0-9]-)F)(\d+)(?![A-Za-z0-9])", re.IGNORECASE)
#: The line of the body that names the row when the title and the branch do not.
ROW_LINE = re.compile(r"^[ \t]*Row:[ \t]*(\S.*)$", re.IGNORECASE | re.MULTILINE)
PREFIX = {"x": "X", "f": "F", "fix-": "Fix-"}

Api = Callable[..., Any]


def api(path: str, method: str = "GET") -> Any:
    """Call the GitHub API, and return its JSON, or None for a missing resource."""
    request = urllib.request.Request(
        f"https://api.github.com/{path}",
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
        },
    )
    for wait in (2, 8, None):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = response.read()
            return json.loads(body) if body.strip() else {}
        except urllib.error.HTTPError as error:
            if error.code == 404 and method == "GET":
                return None
            if wait is None or error.code < 500:
                raise
        except OSError:
            if wait is None:
                raise
        time.sleep(wait)
    raise AssertionError("unreachable")


def row_ids(text: str) -> list[str]:
    """The row IDs ``text`` names, each once."""
    return list(dict.fromkeys(PREFIX[p.lower()] + n for p, n in ROW_ID.findall(text)))


def rows_of(pull: dict[str, Any]) -> list[str] | None:
    """The rows a pull request belongs to, or None when it does not say.

    The title and the branch decide. When they name no row, a ``Row: X315`` or ``Row: none`` line
    in the body does. The rest of the body is not read, because it also cites other rows.
    """
    if named := row_ids(f"{pull['title']}\n{pull['head']['ref']}"):
        return named
    body = re.sub(r"<!--.*?-->", "", pull.get("body") or "", flags=re.DOTALL)
    lines = ROW_LINE.findall(body.replace("\r\n", "\n"))
    rows = row_ids("\n".join(lines))
    if rows or any(re.match(r"none\b", line, re.IGNORECASE) for line in lines):
        return rows
    return None


def hold_of(header: str) -> str:
    """The text of the ``hold:`` line in a row file's header, or an empty string."""
    match = re.search(r"^hold:[ \t]*(\S.*)$", header.split("\n---", 1)[0], re.MULTILINE)
    return match[1].strip() if match else ""


def holds(pull: dict[str, Any], call: Api) -> dict[str, str]:
    """The held rows of a pull request, each with its reason."""
    found = {}
    for row in rows_of(pull) or []:
        file = call(f"repos/{PLANS}/contents/rows/{row}/row.md")
        if file is None:
            # A closed row has no file. A 404 also means that this token cannot see the repository.
            if call(f"repos/{PLANS}/contents/rows") is None:
                raise SystemExit(f"Cannot read the rows of {PLANS}")
            continue
        text = base64.b64decode(file["content"]).decode("utf-8").replace("\r\n", "\n")
        if reason := hold_of(text):
            found[row] = reason
    return found


def check(repo: str, number: int, call: Api) -> int:
    """Print the state of one pull request's rows, and return the exit code."""
    pull = call(f"repos/{repo}/pulls/{number}")
    if pull is None:
        raise SystemExit(f"Cannot read pull request {number}")
    rows = rows_of(pull)
    if rows is None:
        print("This pull request names no row. Put the row's ID in the title, or add a line")
        print("`Row: X315` to the body, or `Row: none` when it belongs to no row.")
        return 1
    held = holds(pull, call)
    for row, reason in held.items():
        print(f"{row} is on hold: {reason}")
        print(f"  https://github.com/{PLANS}/blob/main/rows/{row}/row.md")
    if held:
        print(
            "Do not merge. When the hold is cleared, re-run this job. An edit of the description "
            "starts it too."
        )
        return 1
    print(f"No hold on {', '.join(rows) or 'this pull request, which belongs to no row'}.")
    return 0


def refresh(repo: str, call: Api) -> int:
    """Re-run each check that is out of date, and return 1 when a pull request needs a hand."""
    problems = 0
    page = 1
    while pulls := call(f"repos/{repo}/pulls?state=open&per_page=100&page={page}"):
        page += 1
        for pull in pulls:
            query = f"head_sha={pull['head']['sha']}&event=pull_request&per_page=1"
            runs = call(f"repos/{repo}/actions/workflows/{WORKFLOW}/runs?{query}")
            last = runs["workflow_runs"][0] if runs and runs["workflow_runs"] else None
            blocked = rows_of(pull) is None or bool(holds(pull, call))
            wanted = "failure" if blocked else "success"
            if last is None:
                # Opened before this workflow, or in conflict with its base: GitHub starts no run.
                print(
                    f"#{pull['number']}: no check yet, and it would be a {wanted}. "
                    "Resolve any conflict, then edit the body."
                )
                problems += blocked
            elif last["status"] == "completed" and last["conclusion"] != wanted:
                print(f"#{pull['number']}: {last['conclusion']}, now {wanted}. Re-running.")
                try:
                    call(f"repos/{repo}/actions/runs/{last['id']}/rerun", method="POST")
                except urllib.error.HTTPError as error:
                    print(
                        f"  GitHub refused the re-run ({error.code}). Edit the body to start one."
                    )
                    problems += 1
    return int(problems > 0)


def main(argv: list[str] | None = None) -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--pr", type=int, help="check this pull request")
    what.add_argument(
        "--refresh", action="store_true", help="re-run each check that is out of date"
    )
    args = parser.parse_args(argv)
    repo = os.environ["GITHUB_REPOSITORY"]
    if args.refresh:
        return refresh(repo, api)
    return check(repo, args.pr, api)


if __name__ == "__main__":
    raise SystemExit(main())
