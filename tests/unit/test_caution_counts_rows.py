"""Recompute the verdicts of the caution count study from its committed rows."""

import hashlib
import json
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import caution_counts as study

FOLDER = study.STUDY.artifacts


def samples(rows: pd.DataFrame) -> Iterator[dict[str, Any]]:
    """The fields of each sample that the gates read, in the order of the run."""
    fields = ("i", "estimate", "covered", "fire", "unread", "codes")
    last, sample = -1, {}
    for i, name, covered, fire, unread, codes in zip(
        *(rows[f].tolist() for f in fields), strict=True
    ):
        if i != last:
            if last >= 0:
                yield {"estimates": sample}
            assert i == last + 1
            last, sample = i, {}
        if codes != "refused":
            sample[name] = {
                "covered": None if covered is pd.NA else covered,
                "fire": fire,
                "unread": unread,
                "marks": codes,
            }
    yield {"estimates": sample}


def verdicts(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, bool]]:
    """Apply the gates and the controls of the study, and count the intervals with no caution."""
    groups = dict(list(rows.groupby("law", observed=True)))
    report = study.report({law: samples(groups[law]) for law in study.LAWS})
    shown = rows[rows.covered.notna()]
    clean = shown[shown.codes == ""].groupby(["law", "estimate"], observed=True).covered
    counts, hits = clean.count(), clean.sum()
    table = [
        {
            "kind": kind,
            "law": law,
            "estimate": name,
            "draws": body["draws"],
            **{key: cell[key] for key in ("shown", "silent", "hits", "misses", "fires")},
            "no_caution": int(counts.get((law, name), 0)),
            "no_caution_hits": int(hits.get((law, name), 0)),
        }
        for kind, block in report.items()
        for law, body in block["laws"].items()
        for name, cell in body["estimates"].items()
    ]
    return pd.DataFrame(table), {kind: block["pass"] for kind, block in report.items()}


def test_committed_verdicts() -> None:
    """Every gate passes, and both faulty counts fail, which ``report`` enforces."""
    run = json.loads((FOLDER / "run.json").read_text(encoding="utf-8"))
    archive = FOLDER / "rows.parquet"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == run["rows_sha256"]
    rows = pd.read_parquet(archive)
    assert rows.groupby("law", observed=True).i.nunique().to_dict() == run["samples"]
    assert sum(run["samples"].values()) == run["samples_total"]
    # The flag the gates read is the caution the estimate carried.
    assert np.array_equal(rows.fire, rows.codes.astype(str).str.contains("poor_overlap"))
    found, passed = verdicts(rows)
    assert passed == dict.fromkeys(study.KINDS, True)
    committed = pd.read_csv(FOLDER / "verdicts.csv")
    pd.testing.assert_frame_equal(committed, found, check_dtype=False)
