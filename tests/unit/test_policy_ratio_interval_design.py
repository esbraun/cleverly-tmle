"""Artificial outcomes exercise the design without drawing study keys."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from tests.studies import policy_ratio_interval as study


def _rows(cell, read="ratio"):
    i = np.arange(study.REPLICATES)
    return pd.DataFrame(
        {
            "index": i,
            "cell": cell,
            "read": read,
            "label": "supported",
            "lost": 0,
            "flag": 0,
            "withheld": 0,
            "smoke": False,
            "covered": i < 3800,
            "below": i >= 3900,
            "above": (i >= 3800) & (i < 3900),
            "length": 1.0,
            "today_length": 1.0,
            "none_length": 0.7,
            "today_covered": i < 3500,
            "shown_covered": i < 3500,
            "mutation_covered": i < 3500,
            "mutation_below": i >= 3700,
            "today_below": i >= 3600,
            "reverse_below": i >= 3700,
            "today_above": i < 350,
            "mutation_above": i < 350,
            "none_above": i < 350,
        }
    )


def test_design():
    for cell, reads in study.READS.items():
        for read in reads:
            rows = _rows(cell, read)
            _, checks = study.gates(cell, read, rows)
            assert all(checks.values())
            if not read.startswith("paf_"):
                assert checks
                rows["lost"] = 1
                assert not study.gates(cell, read, rows)[1]["floor"]
            else:
                assert not checks


def test_exact_boundaries():
    for n in (4000, 3152):
        for k in (round(0.931 * n), round(0.049 * n)):
            low, high = study.bounds(k, n)
            assert binom.sf(k - 1, n, low) == pytest.approx(0.005)
            assert binom.cdf(k, n, high) == pytest.approx(0.005)
    assert study.bounds(3723, 4000)[0] < 0.92 <= study.bounds(3724, 4000)[0]
    assert study.bounds(193, 4000)[0] <= 0.04 < study.bounds(194, 4000)[0]


def test_denominators():
    d = _rows("tilt_few", "par_2")
    d.loc[:847, "withheld"] = 1
    d.loc[1, "lost"] = 1
    assert study.gates("tilt_few", "par_2", d)[0]["eligible"] == 3153
    d["withheld"] = 1
    d["lost"] = 0
    assert not study.gates("tilt_few", "par_2", d)[1]["floor"]
    d["cell"] = "paf_missing"
    assert study.gates("paf_missing", "par_2", d)[0]["eligible"] == 4000


@pytest.mark.parametrize(
    "cell,field,gate",
    [
        ("tilt", "reverse_below", "reverse_gain"),
        ("hidden_side", "length", "length"),
        ("shared_event", "mutation_covered", "mutation_floor"),
        ("large", "covered", "ceiling"),
    ],
)
def test_controls(cell, field, gate):
    rows = _rows(cell)
    rows[field] = 0 if field.endswith("below") else 2 if field == "length" else 1
    assert not study.gates(cell, "ratio", rows)[1][gate]


def test_stream():
    d = _rows("large")
    d.loc[0, "smoke"] = True
    with pytest.raises(ValueError):
        study.gates("large", "ratio", d)
    with pytest.raises(ValueError):
        study.gates("large", "ratio", d.iloc[1:])


def test_score_command(monkeypatch, tmp_path):
    import sys

    # Synthetic rows go through the CSV parser, including the ungated tilted reads.
    d = pd.concat(
        [_rows(c, r) for c, reads in study.READS.items() for r in reads], ignore_index=True
    )
    source = tmp_path / "artificial.csv"
    for fail in (False, True):
        out = tmp_path / f"result{fail}.csv"
        if fail:
            d.loc[d.cell == "large", "covered"] = False
        d.to_csv(source, index=False)
        monkeypatch.setattr(sys, "argv", ["study", str(out), "--score", str(source)])
        if fail:
            with pytest.raises(SystemExit, match="1"):
                study.main()
        else:
            study.main()
        assert len(pd.read_csv(out)) == sum(map(len, study.READS.values()))
