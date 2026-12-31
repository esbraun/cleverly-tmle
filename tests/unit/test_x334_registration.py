"""Read the complete published fit sets without rerunning a sample."""

import json

import pandas as pd
import pytest

from tests.studies import x334_driver as driver
from tests.studies import x334_gates as gates
from tests.studies.evidence.document import interval_tables
from tests.studies.evidence.manifest import read_rows


def compare(actual, expected):
    for frame in (actual, expected):
        frame["passed"] = frame.passed.astype("boolean")
        if "old_reported_passed" in frame:
            frame["old_reported_passed"] = frame.old_reported_passed.astype("boolean")
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True),
        expected[actual.columns].reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("slug", driver.RECORDS)
def test_replay(slug):
    record = driver.RECORDS[slug]
    meta = json.loads(record.artifact("manifest.json").read_text())
    specs = list(driver.cells(slug))
    assert meta["configuration"]["fit_sets"] == [vars(s) for s in specs]
    tables = [
        read_rows(record.artifact(k + ".parquet"))
        for k in ("replicates", "property-replicates", "details")
    ]
    actual = gates.replay(record, specs, driver.scenarios, *tables)
    expected = pd.read_csv(record.artifact("gates.csv"))
    assert set(actual) == set(expected)
    compare(actual, expected)
    assert actual.passed.dropna().all()
    changed = expected.copy()
    key = changed.passed.first_valid_index()
    changed.loc[key, "passed"] = not changed.loc[key, "passed"]
    with pytest.raises(AssertionError):
        compare(actual, changed)
    compare(actual, expected)
    assert "\n".join(interval_tables(record)) in record.document_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("cell", "field", "suffix"),
    [
        ("primary_rule", "shown", "reported"),
        ("multinode_rule", "reported", "length"),
        ("multinode_rule", "label", "supported"),
        ("none_hidden", "flag", "flag_share"),
        ("half_hidden", "parts", "parts"),
        ("pricing_sdr_tau5__ate__option", "shown", "reported"),
        ("pricing_sdr_tau5__ate__option", "reported", "length"),
        ("pricing_sdr_tau5__ate__option", "label", "supported"),
        ("pricing_sdr_tau5__ate__option", "flag", "flag_share"),
        ("pricing_sdr_tau5__ate__option", "parts", "parts"),
    ],
)
def test_one_wrong_fit(cell, field, suffix):
    slug = gates.CORRELATED if cell in gates.MULTI else gates.HAZARD
    record = driver.RECORDS[gates.POLICY if cell.endswith("__option") else slug]
    details = read_rows(record.artifact("details.parquet"))
    x = details.loc[details.cell == cell].copy()
    source = "replicates.parquet" if cell in gates.PRIMARY else "property-replicates.parquet"
    fits = read_rows(record.artifact(source))
    if record.slug == gates.CORRELATED:
        fits = fits[fits.cell == cell]
    expected = pd.read_csv(record.artifact("gates.csv"))
    key = cell + "__" + suffix

    def verify():
        rows = gates.supplement(record, x, fits, len(x))
        compare(
            pd.DataFrame([row for row in rows if row["cell"] == key]),
            expected[expected.cell == key].copy(),
        )

    verify()
    i = x.index[x.label == "supported"][0] if field == "label" else x.index[0]
    if field == "reported":
        i = x[field].first_valid_index()
    saved = x.at[i, field]
    x.at[i, field] = (
        "experimental" if field == "label" else 100000 * saved if field == "reported" else not saved
    )
    with pytest.raises(AssertionError):
        verify()
    x.at[i, field] = saved
    verify()
