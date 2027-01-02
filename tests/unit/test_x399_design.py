"""The study's checks on synthetic rows, and its committed results. No draws."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from tests.studies import x399


def test_legacy_threshold():
    for factor in (1.099999, 1.1, 1.100001):
        assert x399.legacy_hide(0.5, 0.5, factor**2 - 0.5) == (factor > 1.1)


def test_coverage_and_controls(tmp_path, monkeypatch):
    x399.design()
    monkeypatch.setattr(x399, "R", (800,) * len(x399.cells))
    rows = []
    for j in range(len(x399.cells)):
        for target in ("par", "paf"):
            fail = (j, target) in {(3, "par"), (4, "paf"), (8, "paf")}
            hits = 0 if j == 5 else 720 if j == 6 else 755 if fail else 756
            for i in range(800):
                rows.append(
                    (j, i, target, 0, 2, int(i >= hits), 1, 1, 0, 1, 0.01, "targeted", "synthetic")
                )
    data = pd.DataFrame(
        rows,
        columns=[
            "j",
            "i",
            "target",
            "truth",
            "hi",
            "lo",
            "se",
            "hide",
            "m",
            "ev",
            "qrmse",
            "status",
            "notes",
        ],
    )
    x399.score(data, tmp_path)
    table = pd.read_csv(tmp_path / "verdicts.csv")
    assert table.clear.all()
    assert set(table[table.cell == "multi_tree"].gate) == {"report"}
    for bad in (data.iloc[1:], pd.concat([data, data.iloc[:1]])):
        with pytest.raises(AssertionError):
            x399.score(bad, tmp_path)
    data.loc[data.j == 0, "lo"] = 1
    data.loc[data.j == 4, "lo"] = 0
    data.loc[data.j == 6, "hide"] = 0
    with pytest.raises(AssertionError):
        x399.score(data, tmp_path)
    table = pd.read_csv(tmp_path / "verdicts.csv")
    assert set(table[~table.clear].cell) == {"ordinary", "rev3", "multi_logit"}


def test_committed_results(tmp_path):
    """Score the committed rows again and compare every output."""
    folder = Path(__file__).resolve().parents[1] / "canonical" / "x399"
    record = json.loads((folder / "manifest.json").read_text())
    for name, recorded in record["artifacts"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == recorded
    criteria = Path(x399.__file__).with_suffix(".md").read_bytes()
    assert hashlib.sha256(criteria).hexdigest() == record["criteria_sha256"]

    rows = pd.read_parquet(folder / "rows.parquet")
    # The truths by enumeration, written out apart from the study module.
    few = ([0.75, 0.25], 0.4, [[0.05, 0.05], [0.05, 0.22]], [[0.9, 0.9], [0.9, 0.01]])
    ref = ([0.75, 0.25], 0.4, [[0.05, 0.22], [0.10, 0.10]], [[0.9, 0.007], [0.9, 0.9]])
    multi = ([0.5, 0.5], *few[1:])
    extrap = ([0.5, 0.5], 0.5, [[0.01, 0.30], [0.05, 0.01]], [[0.9, 0.9], [0.9, 0.002]])
    ordinary = (*few[:3], [[0.9, 0.9], [0.9, 0.65]])
    laws = [ordinary, few, ref, few, ref, multi, multi, extrap, extrap]
    for j, (share, treated, risk, seen) in enumerate(laws):
        q, p = np.array(risk), np.array(seen)
        odds = q / (1 - q) * np.exp(2)
        reference, other = (p * q + (1 - p) * odds / (1 + odds)) @ share
        natural = (1 - treated) * reference + treated * other
        for target, truth in (("par", natural - reference), ("paf", 1 - reference / natural)):
            found = rows.truth[(rows.j == j) & (rows.target == target)]
            np.testing.assert_allclose(found, truth, rtol=1e-12)

    derived = ["below", "above", "hit", "width", "seen"]
    # Score refuses missing or extra keys, limits that are not finite or in order, and a red gate.
    x399.score(rows.drop(columns=derived), tmp_path)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "rows.parquet"), rows, rtol=1e-12)
    for name in ("agreement.csv", "states.csv", "verdicts.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / name), pd.read_csv(folder / name), rtol=1e-9
        )

    # The registered criteria, written out apart from the study module.
    sizes = [4000, 12000, 12000, 4000, 4000, 4000, 4000, 12000, 4000]
    assert rows.groupby("j").i.nunique().tolist() == sizes
    # No half width is below the normal quantile times the standard error.
    assert ((rows.hi - rows.lo) / 2 >= 1.9599 * rows.se).all()
    table = pd.read_csv(folder / "verdicts.csv")
    names = ["ordinary", "few", "ref_p2", "slope", "rev3"]
    names += ["multi_tree", "multi_logit", "extrap", "extrap_slope"]
    required = {}
    for cell in ("ordinary", "few", "ref_p2", "extrap"):
        for target in ("par", "paf"):
            required[cell, target, "all"] = "pass"
            if cell != "ordinary":
                required[cell, target, "restored"] = "pass"
    for cell, target in (("slope", "par"), ("rev3", "paf"), ("extrap_slope", "paf")):
        required[cell, target, "all"] = required[cell, target, "restored"] = "fail"
    required |= {("multi_logit", target, "restored"): "review" for target in ("par", "paf")}
    gates = table.set_index(["cell", "target", "part"]).gate
    assert gates[gates != "report"].to_dict() == required
    for (cell, target, part), gate in required.items():
        found = rows[(rows.j == names.index(cell)) & (rows.target == target)]
        if part == "restored":
            found = found[found.hide == 1]
        n, hits = len(found), int(((found.lo <= found.truth) & (found.truth <= found.hi)).sum())
        if gate == "review":
            assert hits >= 0.90 * n > 0
        else:
            # A two-sided 99% exact interval starts at or above .92 exactly when this tail is small.
            reaches = binom.sf(hits - 1, n, 0.92) <= 0.005
            assert reaches == (gate == "pass"), (cell, target, part)
