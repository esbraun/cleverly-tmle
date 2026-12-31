"""Gate boundaries, power and smoke-only sampling for the static ratio study."""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm

from tests.studies import static_arm_rr_interval as s


def test_sizing():
    def lower(p):
        return binom.isf(0.005, s.R, p) + 1

    assert (lower(0.92), lower(0.04) - 1, lower(0.03), s.R - lower(0.97)) == (3724, 193, 150, 92)

    def risk(hit, above, below, benefit, ordinary=False):
        return (
            binom.cdf(3723, s.R, hit)
            + binom.sf(193, s.R, above)
            + binom.sf(193, s.R, below)
            + (binom.sf(92, s.R, benefit) if ordinary else binom.cdf(149, s.R, benefit))
        )

    z = norm.isf(0.025)
    bound = (2 * z * z + 1) / (12 * z)
    assert (
        1
        - 3 * risk(0.95, 0.025, 0.025, 0.05)
        - risk(0.95, 0.025, 0.025, 0.01, True)
        - np.exp(-2 * s.R * (0.96 * 0.05 / bound) ** 2)
        >= 0.99979
    )
    pilots = [
        (3000, 2873, 88, 12, 167),
        (800, 770, 25, 1, 43),
        (3200, 3063, 0, 5, 356),
        (3000, 2883, 94, 0, 23),
    ]
    failure = sum(
        risk(*(x / n for x in counts), ordinary=i == 3) for i, (n, *counts) in enumerate(pilots)
    )
    assert (
        1 - failure - np.exp(-2 * s.R * ((0.25 - 0.166809) * 2973 / 3000 / 0.3551) ** 2)
        >= 0.99999928
    )


def _cell(law="primary", role=1):
    return pd.DataFrame(
        {
            "law": law,
            "role": role,
            "i": np.arange(1, 4001),
            "smoke": 0,
            "label": "supported",
            "status": "influence_curve",
            "shown": 1,
            "covered": 1,
            "base": 1,
            "above": 0,
            "below": 0,
            "switched": 0,
            "reject": 0,
            "log_factor": 1.25,
            "rr_factor": 1.1,
        }
    )


def test_gates():
    d = _cell()
    assert s.gates(d)["passed"]
    d.loc[0, "log_factor"] += 0.01
    assert s.gates(d)["failed"] == "length"
    for side in ("above", "below", "lost"):
        d = _cell()
        for i in range(277 if side == "lost" else 194):
            d.loc[i, "covered"] = 0
            if side == "lost":
                d.loc[i, "shown"] = 0
            else:
                d.loc[i, side] = 1
        assert not s.gates(d)["passed"]
        d.loc[0, ["shown", "covered", "above", "below"]] = [1, 1, 0, 0]
        assert s.gates(d)["passed"]
    d = _cell(role=2)
    d.loc[:148, "base"] = 0
    assert not s.gates(d)["passed"]
    d.loc[149, "base"] = 0
    assert s.gates(d)["passed"]
    d.loc[150, "covered"] = 0
    assert s.gates(d)["failed"] == "containment"
    for role in (1, 2):
        d = _cell("ordinary", role)
        d.loc[:91, "switched"] = 1
        assert s.gates(d)["passed"] == (role == 1)
        d.loc[92, "shown"] = 0
        assert s.gates(d)["passed"] == (role == 2)


def test_score():
    d = pd.concat([_cell(law, role) for law in s.LAWS for role in (1, 2)], ignore_index=True)
    assert len(s.score(d)) == 8
    for wrong in (d.iloc[1:], pd.concat([d, d.iloc[:1]]), d.assign(smoke=1)):
        with pytest.raises(ValueError):
            s.score(wrong)


def test_smoke():
    seen = set()
    for law in s.LAWS:
        for role in (1, 2):
            for stream in (1, 2):
                k = s.key(law, role, 1, stream, smoke=True)
                assert len(k) == 5 and all(k) and k[0] != s.ROOT and k not in seen
                seen.add(k)
            row = s.attempt(law, role, 1, smoke=True)
            assert row["label"] != "failed"
            if law == "ordinary" and row["shown"]:
                assert row["switched"] == int(role == 2)


def test_committed_verdicts():
    """The committed draws give the committed verdicts, and every gate passes."""
    folder = Path(__file__).resolve().parents[1] / "canonical" / "static_arm_rr_interval"
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    archive = folder / "rows.parquet"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == run["rows_sha256"]
    rows = pd.read_parquet(archive).astype(dict.fromkeys(("law", "label", "status"), str))
    shown = rows[rows.shown == 1]
    truth = shown.law.map({law: a / b for law, (_, _, b, a, _, _) in s.LAWS.items()})
    low, high, old_low, old_high = (shown[name] for name in ("low", "high", "old_low", "old_high"))
    assert ((low > 0) & (low <= old_low) & (old_low < old_high) & (old_high <= high)).all()
    assert (shown.covered == ((low <= truth) & (truth <= high))).all()
    assert (shown.base == ((old_low <= truth) & (truth <= old_high))).all()
    assert (shown.above == (low > truth)).all() and (shown.below == (high < truth)).all()
    np.testing.assert_allclose(shown.log_factor, np.log(high / low) / np.log(old_high / old_low))
    verdicts = s.score(rows)
    assert verdicts.passed.all()
    committed = pd.read_csv(folder / "verdicts.csv", keep_default_na=False)
    assert committed.columns.equals(verdicts.columns)
    for name in ("coverage_by_label", "labels", "statuses"):
        actual, expected = committed.pop(name), verdicts.pop(name)
        for index, mapping in expected.items():
            assert ast.literal_eval(actual[index]) == pytest.approx(mapping, rel=1e-9, abs=0)
    pd.testing.assert_frame_equal(committed, verdicts, check_dtype=False, rtol=1e-9, atol=0)
