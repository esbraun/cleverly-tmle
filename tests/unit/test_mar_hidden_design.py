"""Synthetic counts, hand-made samples and the committed results."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from tests.studies import mar_hidden as study
from tests.studies.evidence.checkout import omitted
from tests.studies.evidence.manifest import read_rows


def test_mar_cutoffs():
    a, b = study.design()
    assert (a, b) == (14886, 14809)
    v = pd.DataFrame(np.full((len(study.cells), 6), b))
    v.loc[0] = a
    v.loc[5, [0, 2, 4, 5]] = b - 1
    v.loc[[6, 7], 1] = b - 1
    v.loc[9:13] = 0
    v.loc[[14, 15], :4] = 0
    v.loc[15, 5] = b - 1
    missing = v * 0
    study.verdict(v, missing)
    missing.loc[15, 5] = 1
    with pytest.raises(AssertionError):
        study.verdict(v, missing)
    missing.loc[15, 5] = 0
    for j, k in [(0, 1), (3, 0), (8, 3), (5, 2), (6, 1), (7, 1), (14, 5), (15, 5)]:
        wrong = v.copy()
        wrong.loc[j, k] += 1 if j in (5, 6, 7, 15) else -1
        with pytest.raises(AssertionError):
            study.verdict(wrong, missing)


def test_committed_results():
    """Score the committed rows again, against truths enumerated here."""
    folder = Path(__file__).resolve().parents[1] / "canonical" / "mar_hidden"
    if omitted(folder):
        pytest.skip("this checkout leaves out the study's files")
    record = json.loads((folder / "manifest.json").read_text())
    assert record["gate"] == study.design()
    for name, recorded in record["artifacts"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == recorded
    criteria = Path(study.__file__).with_suffix(".md").read_bytes()
    assert hashlib.sha256(criteria).hexdigest() == record["criteria_sha256"]

    rows = read_rows(folder / "rows.parquet")
    assert np.array_equal(
        rows[["j", "i", "k"]].to_numpy(), np.indices((16, 16000, 6)).reshape(3, -1).T
    )
    few = (0.25, 0.4, [0.05, 0.05], [0.05, 0.22])
    extrap = (0.5, 0.5, [0.01, 0.30], [0.05, 0.01])
    reference = (0.25, 0.4, [0.05, 0.22], [0.10, 0.10])
    small = (0.012, 0.5, [0.05, 0.05], [0.05, 0.90])
    laws = [few, few, extrap, reference, extrap, few, extrap, extrap, extrap]
    laws += [None, None, extrap, few, few, small, small]
    for j, law in enumerate(laws):
        if law is None:  # the smooth laws, which the module integrates at two resolutions
            continue
        share, treated, control, active = law
        b, u = (q0 * (1 - share) + q1 * share for q0, q1 in (control, active))
        natural = (1 - treated) * b + treated * u
        truth = [u / b, b / natural, u / (1 - u) / (b / (1 - b)), b, u, u - b]
        found = rows.truth.to_numpy()[rows.j == j].reshape(-1, 6)
        np.testing.assert_allclose(found, np.broadcast_to(truth, found.shape), rtol=1e-12)

    hit = (rows.lo <= rows.truth) & (rows.truth <= rows.hi)
    hits = hit.groupby([rows.j, rows.k]).sum().unstack()
    committed = pd.read_csv(folder / "hits.csv", index_col="j")
    assert np.array_equal(hits.to_numpy(), committed.to_numpy())
    withheld = rows.lo.isna() | rows.hi.isna()
    # It raises on the first check that fails.
    assert study.verdict(hits, withheld.groupby([rows.j, rows.k]).sum().unstack()) is None


def test_mar_synthetic_shards(monkeypatch, tmp_path):
    import csv

    monkeypatch.setattr(study, "declared", lambda root: root)
    monkeypatch.setattr(study, "R", 100)
    monkeypatch.setattr(study, "design", lambda: (99, 95))
    for j in range(len(study.cells)):
        folder = tmp_path / str(j % 8 + 1)
        folder.mkdir(exist_ok=True)
        with (folder / f"{j}-0.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            for i in range(100):
                for k in range(6):
                    lo = 1.1 if j in (5, 6, 7, 15) else 0.75
                    held = (j, i, k) == (12, 0, 0)
                    ref = (j, i, k) == (12, 1, 0)
                    writer.writerow(
                        [
                            j,
                            i,
                            k,
                            1.0 + i / 1000,
                            *([None] * 3 if held else [0.1, lo, 1.25]),
                            1.0,
                            2,
                            i % 3,
                            "synthetic",
                            "",
                            "",
                            *([None] * 2 if ref else [0.8, 1.2]),
                            None,
                            "constant" if held else "",
                            "separated" if ref else "",
                        ]
                    )
    study.merge(tmp_path)
    assert len(pd.read_parquet(tmp_path / "rows.parquet")) == 9600
    summary = pd.read_csv(tmp_path / "width.csv").set_index(["j", "k"]).loc[12, 0]
    assert summary.withheld == summary.reference_withheld == 1
    assert summary.coverage == summary.old == 0.99
    table = pd.read_csv(tmp_path / "response.csv")
    assert set(table.loc[table.j == 13, "seen"]) == {"zeros", "ones", "mixed"}
    (folder / f"{j}-0.csv").unlink()
    with pytest.raises(AssertionError):
        study.merge(tmp_path)


def sample(monkeypatch, j, case, dead=None):
    def group(w, a, n, seen, events):
        return (
            [[w, a, 1, 1]] * events + [[w, a, 1, 0]] * (seen - events) + [[w, a, 0, 0]] * (n - seen)
        )

    if case == "natural":
        rows = (
            group(0, 0, 1190, 1050, 30)
            + group(0, 1, 800, 720, 1)
            + group(1, 0, 4, 4, 3)
            + group(1, 1, 6, 5, 0)
        )
    else:
        rows = []
        for w in (0, 1):
            for a in (0, 1):
                rows.extend(
                    group(
                        w,
                        a,
                        500,
                        500 if case == "complete" else 450,
                        0 if a and (case == "constant" or (case == "cut" and w)) else 25,
                    )
                )
    rng = np.random.default_rng
    rng(761).shuffle(rows)
    draw = Mock()
    draw.binomial.side_effect = np.array(rows).T
    monkeypatch.setattr(
        np.random, "default_rng", lambda seed=None: draw if isinstance(seed, list) else rng(seed)
    )
    h = study.H
    bound = h._mar_bound
    original = h._mar_floor if j == 11 else h._mar_nonratio_reach
    cuts = set()

    def probe(first, second, kind, alpha, pooled, scale):
        find = h._qualifying_cuts

        def watch(*args, **kw):
            result = find(*args, **kw)
            if len(result[1]):
                cuts.add((kind, pooled))
            return result

        with patch.object(h, "_qualifying_cuts", watch):
            if dead == "all" or kind == dead:
                with patch.object(h, original.__name__, original):
                    return bound(first, second, kind, alpha, pooled, scale)
            return bound(first, second, kind, alpha, pooled, scale)

    monkeypatch.setattr(h, "_mar_bound", probe)
    results = study.one(j, 0, True)
    assert len(results) == 6
    for row in results:
        held = case == "constant" and row[2] in (0, 2, 4, 5)
        assert row[-2:] == ["constant_arm_cell_plugin" if held else ""] * 2
        if held:
            assert np.isnan(row[4:7] + row[13:15]).all()
    return cuts


def test_constant_arm(monkeypatch):
    sample(monkeypatch, 11, "constant")


def test_natural_only(monkeypatch):
    assert sample(monkeypatch, 15, "natural") == {("rr", True)}


@pytest.mark.parametrize("j", [11, 15])
def test_no_cut(monkeypatch, j):
    assert not sample(monkeypatch, j, "none")


def test_complete(monkeypatch):
    assert not sample(monkeypatch, 11, "complete")


@pytest.mark.parametrize(("j", "kind"), [(11, "rr"), (15, "difference")])
def test_cut(monkeypatch, j, kind):
    assert (kind, False) in sample(monkeypatch, j, "cut")


@pytest.mark.parametrize(("j", "dead"), [(15, "all"), (11, "rr")])
def test_dead(monkeypatch, j, dead):
    with pytest.raises(AssertionError, match="_mar_"):
        sample(monkeypatch, j, "cut", dead)
